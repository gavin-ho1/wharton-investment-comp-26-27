"""One native annual account plus twelve independent, paired management books."""
import json,math
import pandas as pd
from collections import deque
from types import SimpleNamespace
from management import ManagementController,validate_experiment,MODES,SignalDataUnavailable
from shadow_ledger import ShadowBook
from overlay_models import required_observations
from overlay_config import CONFIG as OVERLAY_CONFIG
from execution import fresh_common_prices,valuation_prices
from performance import summarize
from allocation_capture import allocation_record
from sizing_config import CONFIG as SIZING_CONFIG
from review_capture import ReviewCapture
RULE_PARKING={p["name"]:p["parking"] for p in SIZING_CONFIG["policies"]}

RELEASE_ID = '2026-12-03-raw-sizing3-gold'

METRIC_KEYS={'CAGR':'cagr','Sharpe':'sharpe','max_drawdown':'max_dd','final_value':'value',
    'fees':'fees','extra_rebalances':'extra','mean_risky_weight':'mean_risk','risk_off_session_fraction':'off_frac'}
BOOK_CODES={'annual_control': 'B0', 'raw_bil_00': 'B1', 'raw_bil_15': 'B2', 'raw_bil_35': 'B3', 'raw_bil_50': 'B4', 'raw_bil_65': 'B5', 'raw_bil_85': 'B6', 'raw_cash_00': 'B7', 'raw_cash_15': 'B8', 'raw_cash_35': 'B9', 'raw_cash_50': 'B10', 'raw_cash_65': 'B11', 'raw_cash_85': 'B12', 'fixed_bil_35': 'B13', 'fixed_bil_65': 'B14', 'fixed_bil_84': 'B15', 'raw_bilgld_35': 'B16', 'raw_gld_35': 'B17'}


def metric_export(metrics):
    # Reporting precision only; internal accounting and Object Store retain full
    # precision. Short readable keys keep all eight metrics below 200 characters.
    payload={short:None if metrics[key] is None else float(format(metrics[key],'.7g'))
             for key,short in METRIC_KEYS.items()}
    serialized=json.dumps(payload,separators=(',',':'),allow_nan=False)
    if len(serialized)>200:raise RuntimeError('Metric entry exceeds 200-character export budget')
    return serialized


def validate_ablation(cfg,common):
    keys={'books','native_control','nav_tolerance_usd','cash_tolerance_usd','quantity_tolerance',
          'native_delisting_tag','save_object_store','artifact_prefix','maximum_virtual_fills',
          'plot_books','plot_risk_scales','maximum_custom_series'}
    if not isinstance(cfg,dict) or set(cfg)!=keys:raise ValueError('ABLATION missing/unknown keys')
    expected=set(MODES)
    if not isinstance(cfg['books'],list) or len(cfg['books'])!=len(expected):raise ValueError('Expected complete sixteen-book factorial')
    seen=set()
    for book in cfg['books']:
        if not isinstance(book,dict) or set(book)!={'name','quarterly_rebalance','risk_method'}:raise ValueError('Invalid ablation book keys')
        validate_experiment({**common,**book});seen.add(book['name'])
    if seen!=expected:raise ValueError('Missing/duplicate factorial book')
    if cfg['native_control']!='annual_control':raise ValueError('Native control must be annual_control')
    for k in ['nav_tolerance_usd','cash_tolerance_usd','quantity_tolerance']:
        v=cfg[k]
        if isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or v<=0:raise ValueError('Invalid '+k)
    if type(cfg['maximum_virtual_fills']) is not int or cfg['maximum_virtual_fills']<1:raise ValueError('Invalid maximum_virtual_fills')
    if not isinstance(cfg['plot_books'],list) or len(cfg['plot_books'])!=len(set(cfg['plot_books'])) or not set(cfg['plot_books'])<=expected:
        raise ValueError('plot_books must contain unique known book names')
    if type(cfg['plot_risk_scales']) is not bool or type(cfg['maximum_custom_series']) is not int or cfg['maximum_custom_series']<1:
        raise ValueError('Invalid explicit chart quota policy')
    if len(cfg['plot_books'])*(2 if cfg['plot_risk_scales'] else 1)+1>cfg['maximum_custom_series']:
        raise ValueError('Configured chart series exceed explicit organization quota')
    if type(cfg['save_object_store']) is not bool:raise ValueError('save_object_store must be explicit boolean')
    for k in ['native_delisting_tag','artifact_prefix']:
        if not isinstance(cfg[k],str) or not cfg[k]:raise ValueError('Missing '+k)
    return cfg


class AblationController:
    signal_policy_contract='retain_previous_scale_v1'
    allocation_capture_contract='durable_insights_v1'

    def __init__(self,algorithm,cfg,common,history,parking,signals):
        self.a=algorithm;self.cfg=validate_ablation(cfg,common);self.common=common
        if not hasattr(algorithm,'_capture_allocation') or not callable(algorithm._capture_allocation):
            raise RuntimeError('Missing durable allocation capture callback; replace main.py before running')
        if not hasattr(algorithm,'_management_session_closes') or not callable(algorithm._management_session_closes):
            raise RuntimeError('Missing hourly recovery callback; replace main.py with the matching experiment version before starting')
        from AlgorithmImports import Insight,InsightDirection
        self.raw_signal_cache={}
        detector={k:OVERLAY_CONFIG[k] for k in ["window","reference_windows","lower_enter_quantile","lower_exit_quantile","eigenvalue_floor"]}
        self.review_capture=ReviewCapture(algorithm,SIZING_CONFIG,detector,Insight,InsightDirection.FLAT)
        self.books={};self.managers={};self.contexts={};self.pending_native=deque()
        self.history_source=history;self.history_date=None;self.history_cache={};self.history_failures={}
        self.price_cache={};self.history_requests=0;self.hourly_repairs=[]
        self.maximum_history=OVERLAY_CONFIG['window']+OVERLAY_CONFIG['reference_windows']+2
        self.max_nav_difference=0.;self.max_cash_difference=0.;self.reconciliations=0
        self.migrations_seen=0;self.annual_target_records=[]
        for row in cfg['books']:
            name=row['name'];experiment={**common,**row}
            ctx=SimpleNamespace(cfg=algorithm.cfg,market=algorithm.market,pending=None,_formation_work=None,
                pending_kind='annual',formation_date=None,raw_signal_cache=self.raw_signal_cache,gold=algorithm._gold_parking,
                set_runtime_statistic=lambda k,v,n=name:self.progress(n,k,v))
            self.contexts[name]=ctx
            self.books[name]=ShadowBook(name,algorithm.cfg['initial_cash'],algorithm.cfg['execution'],cfg['maximum_virtual_fills'])
            self.managers[name]=ManagementController(ctx,experiment,self.history,parking,signals)
        if cfg['save_object_store']:
            self.artifact_key=str(algorithm.project_id)+'/'+cfg['artifact_prefix']+'/'+str(algorithm.algorithm_id)+'.json'
            if not algorithm.object_store.save(self.artifact_key,json.dumps({'status':'INITIALIZED','config':algorithm.cfg,'common':common,'ablation':cfg})):
                raise RuntimeError('Object Store export requested but unavailable; Free accounts must set ABLATION.save_object_store=False')

    def progress(self,name,key,value):

        self.a.set_runtime_statistic('Management progress',name+' | '+key+' | '+str(value))

    def report_review_coverage(self):
        counts={BOOK_CODES[name]:len(manager.missed_reviews) for name,manager in self.managers.items()}
        text=json.dumps(counts,separators=(',',':'))
        if len(text)>200:raise RuntimeError('Missing-review count export exceeds reporting budget')
        self.a.set_runtime_statistic('Ablation missed reviews',text)

    def seed_price_history(self,prices,cutoff):

        for symbol,series in prices.items():
            series=series.loc[series.index<pd.Timestamp(cutoff)].copy()
            if series.index.duplicated().any() or series.empty:raise RuntimeError('Invalid shared annual risk-history seed')
            self.price_cache[symbol]=series.tail(self.maximum_history)
        self.history_cache={};self.history_date=None

    def history(self,symbols,n,cutoff):
        if cutoff!=self.history_date:self.history_cache={};self.history_failures={};self.history_date=cutoff
        key=(tuple(sorted(str(s.id) for s in symbols)),n)
        if key in self.history_failures:raise SignalDataUnavailable(self.history_failures[key])
        if key not in self.history_cache:
            # Enough rows is not enough: a missing close may leave a long but
            # misaligned cache. Repair with observed daily history, never ffill.
            problems=self.history_problems(symbols,n,cutoff)
            missing=list(problems)
            if missing:
                requested=list(dict.fromkeys(missing+[self.a.market]))
                supplied=self.history_source(requested,self.maximum_history,cutoff)
                self.seed_price_history(supplied,cutoff);self.history_date=cutoff;self.history_requests+=1
                remaining=self.history_problems(symbols,n,cutoff)
                # Refreshing SPY can expose an additional real session absent
                # from its old cache. Fetch newly affected names once as well.
                newly_missing=[s for s in remaining if s not in requested]
                if newly_missing:
                    supplied=self.history_source(list(dict.fromkeys(newly_missing+[self.a.market])),self.maximum_history,cutoff)
                    self.seed_price_history(supplied,cutoff);self.history_date=cutoff;self.history_requests+=1
                    remaining=self.history_problems(symbols,n,cutoff)
                if remaining:
                    for symbol,problem in remaining.items():
                        if (problem['reason']!='missing_or_invalid_dates'
                                or problem['count']>self.common['signal_recovery_max_sessions_per_symbol']):continue
                        actual=self.a._management_session_closes(symbol,problem['dates'],cutoff)
                        for stamp,price in actual.items():
                            stamp=pd.Timestamp(stamp)
                            if str(stamp.date()) not in problem['dates'] or stamp>=pd.Timestamp(cutoff):
                                raise RuntimeError('Hourly recovery supplied an unrequested/future session')
                            if not math.isfinite(price) or price<=0:raise RuntimeError('Invalid observed hourly recovery price')
                            self.price_cache[symbol].loc[stamp]=price
                            self.hourly_repairs.append({'sid':str(symbol.id),'session':str(stamp.date()),
                                'price':float(price),'as_of':str(cutoff),'source':'actual_terminal_hourly_bar'})
                        self.price_cache[symbol]=self.price_cache[symbol].sort_index().tail(self.maximum_history)
                    self.a.set_runtime_statistic('Ablation hourly repairs',str(len(self.hourly_repairs)))
                    remaining=self.history_problems(symbols,n,cutoff)
                if remaining:
                    details=[{'sid':str(s.id),**problem} for s,problem in remaining.items()]
                    message='Aligned signal history unavailable cutoff='+str(cutoff)+' '+json.dumps(details,sort_keys=True)
                    self.history_failures[key]=message
                    raise SignalDataUnavailable(message)
            self.history_cache[key]={s:self.price_cache[s].loc[lambda x:x.index<pd.Timestamp(cutoff)].copy() for s in symbols}
        return self.history_cache[key]

    def history_problems(self,symbols,n,cutoff):
        market=self.a.market;end=pd.Timestamp(cutoff)
        if market not in self.price_cache:
            return {s:{'reason':'benchmark_calendar_unavailable'} for s in symbols}
        index=self.price_cache[market].loc[lambda x:x.index<end].index[-n:]
        if len(index)!=n:
            return {s:{'reason':'insufficient_benchmark_calendar','required':n,'available':len(index)} for s in symbols}
        problems={}
        for s in symbols:
            if s not in self.price_cache:
                problems[s]={'reason':'uncached_symbol'};continue
            source=self.price_cache[s]
            if source.index.duplicated().any():
                problems[s]={'reason':'duplicate_dates'};continue
            values=pd.to_numeric(source.reindex(index),errors='coerce')
            invalid=values.isna()|~values.map(math.isfinite)|(values<=0)
            if invalid.any():
                problems[s]={'reason':'missing_or_invalid_dates','count':int(invalid.sum()),
                    'dates':[str(d.date()) for d in values.index[invalid][:5]]}
        return problems

    def update_price_cache(self,data):
        stamp=pd.Timestamp(self.a.time.date())
        symbols=set(self.price_cache)|{self.a.market}|{m.parking for m in self.managers.values()}
        for symbol in symbols:
            if symbol not in data.bars or data.bars[symbol].end_time!=self.a.time:continue
            if symbol not in self.price_cache:self.price_cache[symbol]=pd.Series(index=pd.DatetimeIndex([]),dtype=float)
            self.price_cache[symbol].loc[stamp]=float(data.bars[symbol].close)
            self.price_cache[symbol]=self.price_cache[symbol].sort_index().tail(self.maximum_history)

    def annual_targets(self,weights,cutoff,sectors):
        if set(weights)!=set(sectors):raise RuntimeError('Annual target sector mapping must cover exactly selected symbols')
        record=allocation_record(weights,sectors,cutoff,self.a.time)
        self.a._capture_allocation(record)
        self.annual_target_records.append(record)
        for name,m in self.managers.items():
            ctx=self.contexts[name]
            if ctx.pending is not None:raise RuntimeError('Prior virtual orders not executed: '+name)
            m.sectors=dict(sectors)
            ctx.formation_date=cutoff;ctx.pending=m.annual_targets(weights,cutoff)
        self.report_review_coverage()
        self.review_capture.save(self.managers)
        return dict(weights)

    def migrate(self,source,target,when):
        if source in self.price_cache:
            if target in self.price_cache and not self.price_cache[target].empty:raise RuntimeError('Overlapping virtual rename price-cache identities')
            self.price_cache[target]=self.price_cache.pop(source)
        self.history_cache={};self.history_date=None
        for name,book in self.books.items():
            book.migrate(source,target,when);self.managers[name].migrate(source,target)

    def corporate_actions(self,data,split_occurred):
        for symbol,event in data.splits.items():
            if event.type!=split_occurred:continue
            if event.time>self.a.time:raise RuntimeError('Future virtual split')
            if symbol in self.price_cache:
                prior=self.price_cache[symbol].index<pd.Timestamp(event.time).normalize()
                self.price_cache[symbol].loc[prior]*=float(event.split_factor)
                self.history_cache={};self.history_date=None
            for book in self.books.values():book.split(symbol,float(event.split_factor),float(self.a.securities[symbol].price),self.a.time)
        for symbol,event in data.dividends.items():
            if event.time>self.a.time:raise RuntimeError('Future virtual dividend')
            for book in self.books.values():book.dividend(symbol,float(event.distribution),self.a.time)

    def execute_pending(self,data):
        a=self.a
        if a.time>=a._close_for_day():return
        due=[];symbols={a.market}
        for name,book in self.books.items():
            ctx=self.contexts[name]
            if ctx.pending is None or a.time.date()<=ctx.formation_date:continue
            intended=a._next_session_date(ctx.formation_date)
            if a.time.date()!=intended:raise RuntimeError('Missed virtual execution session: '+name+' '+str(intended))
            due.append(name);symbols.update(ctx.pending);symbols.update(book.positions)
            symbols.add(self.managers[name].parking)
            if RULE_PARKING[name] in ("BIL_GLD","GLD"):symbols.add(self.a._gold_parking)
        if not due:return
        # Paired execution: no variant wins merely because BIL or a selected stock
        # was missing at one book's earlier fill time. Native control waits too.
        prices=fresh_common_prices(data.bars,symbols,a.time)
        if prices is None:return
        for s in symbols:
            if not a.securities[s].is_tradable or not a.securities[s].has_data:raise RuntimeError('Untradable virtual execution source')
        for name in due:
            book=self.books[name];ctx=self.contexts[name]
            fills=book.rebalance(ctx.pending,prices,a.time,ctx.pending_kind)
            if name==self.cfg['native_control']:
                for f in fills:self.pending_native.append(f)
            self.managers[name].executed(ctx.pending_kind,a.time);ctx.pending=None

    def native_fill(self,event):
        a=self.a;control=self.books[self.cfg['native_control']]
        fee=float(event.order_fee.value.amount);q=float(event.fill_quantity);price=float(event.fill_price)
        currency=event.order_fee.value.currency
        if not math.isfinite(fee) or fee<0:raise RuntimeError('Invalid native fee amount: '+str(fee))
        # LEAN OrderFee.Zero uses Currencies.NullCurrency. A zero amount has no
        # currency exposure; nonzero foreign charges must still fail explicitly.
        if fee!=0. and currency!='USD':
            raise RuntimeError('Nonzero non-USD native fee: '+json.dumps({'sid':str(event.symbol.id),
                'amount':fee,'currency':str(currency),'order_id':event.order_id},sort_keys=True))
        if not math.isfinite(q) or q==0 or not math.isfinite(price) or price<0:
            raise RuntimeError('Invalid native fill quantity/price')
        order=a.transactions.get_order_by_id(event.order_id)
        if order.tag==self.cfg['native_delisting_tag']:
            if q>=0:raise RuntimeError('Unexpected direction for native delisting')
            if event.symbol not in control.positions or abs(control.positions[event.symbol]+q)>self.cfg['quantity_tolerance']:
                raise RuntimeError('Native delisting does not close the reconciled control position')
            for name,book in self.books.items():
                book.settle(event.symbol,price,fee/abs(q),a.time)
                self.managers[name].retire(event.symbol,a.time)
            return
        if price==0:raise RuntimeError('Zero-price native fill outside delisting settlement')
        if not self.pending_native:raise RuntimeError('Unmatched native fill outside annual control plan')
        planned=self.pending_native.popleft()
        if (planned['sid']!=str(event.symbol.id) or abs(planned['quantity']-q)>self.cfg['quantity_tolerance']
                or abs(planned['price']-price)*abs(q)>self.cfg['nav_tolerance_usd']
                or abs(planned['fee']-fee)>self.cfg['cash_tolerance_usd']):
            raise RuntimeError('Native control fill disagrees with simulated fill: '+str(event.symbol.id))

    def close(self,data,native_nav,benchmark_nav):
        a=self.a
        if self.pending_native:raise RuntimeError('Unmatched expected native fills at session close')
        for name,book in self.books.items():
            prices,stale=valuation_prices(data.bars,set(book.positions)|{a.market},a._observed_marks,
                a.securities,a.time,a.market,a.cfg['execution']['max_mark_age_hours'])
            nav=book.nav(prices);book.values.append((a.time.date(),nav))
            book.last_stale_age=max([v['age_hours'] for v in stale],default=0.)
            manager=self.managers[name]
            book.scales.append(manager.scale)
            book.exposures.append(sum(q*prices[s] for s,q in book.positions.items() if s not in (manager.parking,a._gold_parking))/nav)
            if name in self.cfg['plot_books']:
                a.plot('Ablation NAV',name,nav)
                if self.cfg['plot_risk_scales']:a.plot('Ablation risk scale',name,manager.scale)
            ctx=self.contexts[name]
            if ctx.pending is not None and a.time.date()>ctx.formation_date:
                raise RuntimeError('Virtual orders did not execute on intended session: '+name)
        control=self.books[self.cfg['native_control']]
        nav_difference=abs(control.values[-1][1]-native_nav);cash_difference=abs(control.cash-float(a.portfolio.cash))
        self.max_nav_difference=max(self.max_nav_difference,nav_difference)
        self.max_cash_difference=max(self.max_cash_difference,cash_difference)
        if nav_difference>self.cfg['nav_tolerance_usd'] or cash_difference>self.cfg['cash_tolerance_usd']:
            raise RuntimeError('Shadow/native control mismatch: NAV='+str(nav_difference)+' cash='+str(cash_difference))
        native={h.symbol:float(h.quantity) for h in a.portfolio.values() if h.invested}
        for s in set(native)|set(control.positions):
            nq=native[s] if s in native else 0.;vq=control.positions[s] if s in control.positions else 0.
            if abs(nq-vq)>self.cfg['quantity_tolerance']:raise RuntimeError('Native/control quantity mismatch: '+str(s.id))
        self.reconciliations+=1
        a.set_runtime_statistic('Ablation reconciled sessions',str(self.reconciliations))
        a.set_runtime_statistic('Ablation max NAV difference',format(self.max_nav_difference,'.8g'))
        a.set_runtime_statistic('Ablation max cash difference',format(self.max_cash_difference,'.8g'))
        a.plot('Ablation NAV','SPY matched',benchmark_nav)
        self.update_price_cache(data)
        a.set_runtime_statistic('Ablation extra history requests',str(self.history_requests))
        next_session=a._next_session_date(a.time.date())
        # The platform may enforce an earlier end than the requested config. Do
        # not queue trades beyond that known execution boundary.
        if next_session<=a.end_date.date():
            for manager in self.managers.values():manager.after_close(a.time.date(),next_session)
        self.report_review_coverage()
        self.review_capture.save(self.managers)

    def finish(self,valid,status):
        a=self.a;results={}
        self.report_review_coverage()
        unexecuted=[];failures=[]
        for name,book in self.books.items():
            ctx=self.contexts[name]
            if ctx.pending is not None:
                # A newly formed decision at a legitimately truncated final close
                # has not affected NAV. Disclose it; never execute a synthetic fill.
                if status.startswith('PARTIAL WINDOW') and book.values and ctx.formation_date==book.values[-1][0]:unexecuted.append(name)
                else:valid=False;failures.append(BOOK_CODES[name]+':pending')
            if book.last_stale_age>a.cfg['execution']['final_max_mark_age_hours']:
                valid=False;failures.append(BOOK_CODES[name]+':stale='+format(book.last_stale_age,'.4g')+'h')
            if len(book.values)!=len(a.rf_values):valid=False;failures.append(BOOK_CODES[name]+':length')
        a.set_runtime_statistic('Ablation unexecuted final decisions',','.join(unexecuted) if unexecuted else 'none')
        if not valid:
            if failures:a.set_runtime_statistic('Ablation failed checks',';'.join(failures))
            a.set_runtime_statistic('Ablation status','INCOMPLETE — no validated comparison')
            return {'valid':False}
        for name,book in self.books.items():
            metrics=summarize(book.values,a.rf_values,a.cfg)
            metrics.update(fees=book.fees,virtual_fills=len(book.fills),
                rebalances=len(self.managers[name].executions),extra_rebalances=self.managers[name].extra_submitted,
                mean_risky_weight=float(sum(book.exposures)/len(book.exposures)),
                risk_off_session_fraction=sum(s<1 for s in book.scales)/len(book.scales),
                missed_reviews=len(self.managers[name].missed_reviews),
                turnover_notional=book.turnover)
            results[name]=metrics


            a.set_runtime_statistic(name+' metrics',metric_export(metrics))
        a.set_runtime_statistic('Ablation status',status+('; MISSING SIGNAL REVIEWS' if any(m.missed_reviews for m in self.managers.values()) else ''))
        a.set_runtime_statistic('Ablation observations',str(len(a.rf_values)))
        a.set_runtime_statistic('Ablation export','metrics + selected NAV curves; native orders are annual control only' if not self.cfg['save_object_store'] else 'Object Store full ledgers requested')
        if self.cfg['save_object_store']:
            payload={'status':status,'native_control':self.cfg['native_control'],'config':a.cfg,'ablation':self.cfg,
                'common_management':self.common,'results':results,'annual_targets':self.annual_target_records,
                'signal_history_repairs':self.hourly_repairs,
                'rf':a.rf_values,'benchmark_nav':[(str(d),v) for d,v in a.benchmark_values],
                'control_reconciliation':{'sessions':self.reconciliations,'max_nav_difference':self.max_nav_difference,'max_cash_difference':self.max_cash_difference},
                'books':{name:{'nav':[(str(d),v) for d,v in book.values],'fills':book.fills,
                    'actions':book.actions,'scales':book.scales,'risky_weights':book.exposures,
                    'decisions':self.managers[name].decisions,'missed_reviews':self.managers[name].missed_reviews} for name,book in self.books.items()}}
            if not a.object_store.save(self.artifact_key,json.dumps(payload,sort_keys=True,allow_nan=False)):
                raise RuntimeError('Could not save requested ablation artifact')
            a.set_runtime_statistic('Ablation artifact',self.artifact_key)
        return results
