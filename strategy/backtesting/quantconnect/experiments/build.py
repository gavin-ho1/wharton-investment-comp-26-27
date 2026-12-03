"""Generate ONE flat QuantConnect project for a twelve-book shared-selection ablation."""
from pathlib import Path
import hashlib,json,shutil,zipfile
from build_support import HISTORY,replace_once,BASE,ROOT,RELEASE


def combined_main():
    s=(BASE/'main.py').read_text()
    s=replace_once(s,'from selection_engine import HistoricalSelectionEngine',
        'from selection_engine import HistoricalSelectionEngine\nfrom experiment_config import EXPERIMENT,ABLATION,ALLOCATION_CAPTURE\nfrom allocation_capture import AllocationCapture,validate_capture\nfrom management import validate_experiment,session_close_history\nfrom ablation import AblationController,validate_ablation')
    s=replace_once(s,'        self.cfg=validate_config(CONFIG)',
        "        validate_capture(ALLOCATION_CAPTURE)\n        validate_experiment(EXPERIMENT)\n        validate_ablation(ABLATION,EXPERIMENT)\n        if not hasattr(AblationController,'signal_policy_contract') or AblationController.signal_policy_contract!='retain_previous_scale_v1':\n            raise RuntimeError('Stale ablation.py: replace it with the matching missing-signal policy version')\n        if not hasattr(AblationController,'allocation_capture_contract') or AblationController.allocation_capture_contract!='durable_insights_v1':\n            raise RuntimeError('Stale ablation.py: missing durable allocation capture; replace it before running')\n        self.cfg=validate_config(CONFIG)\n        self.log('MANAGEMENT CONFIG SOURCE: experiment_config.py '+json.dumps({'common':EXPERIMENT,'ablation':ABLATION,'allocation_capture':ALLOCATION_CAPTURE},sort_keys=True))")
    s=replace_once(s,"'performance', 'strategy_config']", "'performance', 'strategy_config', 'experiment_config', 'management', 'risk_math', 'shadow_ledger', 'ablation', 'allocation_capture']")
    s=replace_once(s,'        self.pending=None\n        self.formation_date=None',
        "        self.pending=None\n        self._research_last_stale_age=0.\n        self.formation_date=None")
    s=replace_once(s,'        self._selection=HistoricalSelectionEngine(self)',
        "        self.set_portfolio_construction(NullPortfolioConstructionModel())\n        self.set_execution(NullExecutionModel())\n        self._allocation_capture=AllocationCapture(self,ALLOCATION_CAPTURE,Insight,InsightDirection.FLAT)\n        parking=self.add_equity(EXPERIMENT['parking_ticker'],Resolution.HOUR,fill_forward=False,\n            data_normalization_mode=DataNormalizationMode.RAW).symbol\n        signals={}\n        for ticker in EXPERIMENT['geometry_tickers']:\n            signals[ticker]=self.add_equity(ticker,Resolution.HOUR,fill_forward=False,\n                data_normalization_mode=DataNormalizationMode.RAW).symbol\n        self._ablation=AblationController(self,ABLATION,EXPERIMENT,self._management_history,parking,signals)\n        self.set_runtime_statistic('Ablation native control',ABLATION['native_control'])\n        self.set_runtime_statistic('Research requested end',self.cfg['end_date'])\n        self._selection=HistoricalSelectionEngine(self)")
    s=replace_once(s,'    def _subscribe_continuation(self,symbol):',
        '    def _capture_allocation(self,record):\n        self._allocation_capture.save(record)\n\n    def _subscribe_continuation(self,symbol):')
    s=replace_once(s,'    def _work_minutes_before_deadline(self):',HISTORY+'    def _work_minutes_before_deadline(self):')
    s=replace_once(s,'    def _management_history(self,symbols,observations,cutoff):',
        "    def _management_session_closes(self,symbol,dates,cutoff):\n        return session_close_history(self,symbol,dates,cutoff,Resolution.HOUR,DataNormalizationMode.SCALED_RAW,TradeBar)\n\n    def _management_history(self,symbols,observations,cutoff):")
    s=replace_once(s,'                self._identity_bridges.check_filled_order(event)',
        '                self._identity_bridges.check_filled_order(event)\n                self._ablation.native_fill(event)')
    s=replace_once(s,'            self._identity_bridges.advance(data)',
        "            self._identity_bridges.advance(data)\n            transfers=self._identity_bridges.transfers\n            while self._ablation.migrations_seen<len(transfers):\n                record=transfers[self._ablation.migrations_seen]\n                item=next(v for v in self._identity_bridges.rules if v['config']['from_sid']==record['from_sid'])\n                self._ablation.migrate(item['old'],item['new'],self.time)\n                self._ablation.migrations_seen+=1\n            self._ablation.corporate_actions(data,SplitType.SPLIT_OCCURRED)")
    s=replace_once(s,'            self._execute_pending(data)', "            self._ablation.execute_pending(data)\n            if self.pending is None or self._ablation.contexts[ABLATION['native_control']].pending is None:\n                self._execute_pending(data)")
    s=replace_once(s,"            self.replay_failure=type(exc).__name__\n            self.debug('REPLAY_FAILURE", "            self.replay_failure=type(exc).__name__\n            self.set_runtime_statistic('Research failure',self.replay_failure+' '+str(exc))\n            self.debug('REPLAY_FAILURE")
    s=replace_once(s,'        if stale:\n',"        self._research_last_stale_age=max([mark['age_hours'] for mark in stale],default=0.)\n        if stale:\n")
    s=replace_once(s,"        self.rf_values.append(float(self.risk_free_interest_rate_model.get_interest_rate(self.time)))",
        "        self.rf_values.append(float(self.risk_free_interest_rate_model.get_interest_rate(self.time)))\n        self._ablation.close(data,marked_nav,self.benchmark_wealth)")
    s=replace_once(s,'    def _subscribe_continuation(self,symbol):',
        "    def _end_close_matches(self,last):\n        if last is None or self.time.date()<last:return False\n        if self.time.date()==last:return self.time>=self._close_for_day()\n        next_midnight=(pd.Timestamp(last)+pd.Timedelta(days=1)).to_pydatetime()\n        next_open=self.securities[self.clock].exchange.hours.get_next_market_open(next_midnight,False)\n        return pd.Timestamp(self.time)<pd.Timestamp(next_open)\n\n    def _subscribe_continuation(self,symbol):")
    s=s[:s.index('    def on_end_of_algorithm(self):')]+FINISH
    return s.replace('2026-11-30-identity-bridge2',RELEASE)


FINISH='''    def on_end_of_algorithm(self):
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
'''


def probe_source(main):
    s=main
    # This probe has no selection worker; omit that unused method and scope text
    # to keep the native test readable and below QC's per-file source limit.
    begin=s.index('    def _work_minutes_before_deadline(self):')
    end=s.index('    def _close_for_day(self):',begin)
    s=s[:begin]+s[end:]
    s=s.replace('from fundamentals import value, number, snapshot, cheap_screen, collect_statements, features, MissingData','from fundamentals import MissingData')
    header_end=s.index('"""',3)+3
    s='"""Short native twelve-book accounting/rename probe; no screening."""'+s[header_end:]
    s='\n'.join("        self.log('REPLAY_SCOPE: native accounting and rename probe only')" if line.startswith("        self.log('REPLAY_SCOPE:") else line for line in s.split('\n'))
    s=s.replace('from factor_math import screen_failures, rank\n','').replace('from collections import Counter\n','').replace('from time import perf_counter\n','')
    s=replace_once(s,'from inspect import signature','from inspect import signature\nfrom types import SimpleNamespace')
    s=replace_once(s,"RELEASE_ID = '2026-12-01-management1'", "PROBE_CONFIG={'start_date':'2026-02-20','end_date':'2026-03-05','decision_dates':['2026-02-20'],'source_weight':0.20,'expected_sessions':10,'source_sid':'DV R735QTJ8XC9X','source_label':'DV','old_ticker':'ATGE','new_ticker':'CVSA','rename_date':'2026-02-24','prior_session':'2026-02-23'}\nCONFIG={**CONFIG,'start_date':PROBE_CONFIG['start_date'],'end_date':PROBE_CONFIG['end_date'],'decision_dates':PROBE_CONFIG['decision_dates']}\nRELEASE_ID = '2026-12-01-management1'")
    s=replace_once(s,"        self._selection=HistoricalSelectionEngine(self)\n        self._selection.initialize_historical_selection()\n        self.add_universe(self._selection._select)",
        "        if set(PROBE_CONFIG)!={'start_date','end_date','decision_dates','source_weight','expected_sessions','source_sid','source_label','old_ticker','new_ticker','rename_date','prior_session'}:raise ValueError('Unexpected native probe config keys')\n        if not 0<PROBE_CONFIG['source_weight']<1:raise ValueError('Invalid native probe source weight')\n        if self.cfg['identity_bridges']:raise RuntimeError('Native continuity probe requires no manual identity bridge')\n        self._probe_seeded=False\n        self._probe_source=self._subscribe_continuation(Symbol(SecurityIdentifier.parse(PROBE_CONFIG['source_sid']),PROBE_CONFIG['source_label']))\n        self._probe_prior=None;self._probe_rename_events=0;self._probe_fresh_rename=False\n        self._selection=SimpleNamespace(_advance_formation=lambda:None)\n        self.log('NATIVE ABLATION PROBE ONLY; SOURCE: native_probe.py '+json.dumps(PROBE_CONFIG,sort_keys=True))")
    s=replace_once(s,'            self._identity_bridges.advance(data)',
        '            self._probe_native_rename(data)\n            self._identity_bridges.advance(data)')
    s=replace_once(s,'            self._selection._advance_formation()',
        "            if not self._probe_seeded:\n                self.formation_date=self.time.date()\n                w=PROBE_CONFIG['source_weight']\n                self.pending=self._ablation.annual_targets({self._probe_source:w,self.market:1-w},self.formation_date,{self._probe_source:'Education test sleeve',self.market:'Broad market test sleeve'})\n                self.previous_benchmark=float(self.securities[self.market].price)\n                self.next_formation=1\n                self._probe_seeded=True\n            self._selection._advance_formation()")
    # Probe seeds from first clock minute; SPY has an hourly subscription, so first
    # minute its price can be zero. Use exact past adjusted history as annual loader does.
    s=s.replace("self.previous_benchmark=float(self.securities[self.market].price)",
        "past=self._management_history([self.market],2,self.formation_date)\n                self.previous_benchmark=float(past[self.market].iloc[-1])")
    s+='''        if (valid and 'annual_control' in comparisons and self._ablation.migrations_seen==0
                and self._probe_rename_events==1 and self._probe_fresh_rename
                and self._ablation.reconciliations==PROBE_CONFIG['expected_sessions']):
            self.set_runtime_statistic('Native ablation probe','PASS — all 12 books and native control reconciled')
        else:
            self.set_runtime_statistic('Native ablation probe','FAIL — inspect ablation status and diagnostics')
'''
    s+=NATIVE_RENAME_PROBE
    return s


NATIVE_RENAME_PROBE='''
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
'''


def build():
    dest=ROOT/'ablation';dest.mkdir(exist_ok=True)
    for f in dest.glob('*.py'):f.unlink()
    for f in BASE.glob('*.py'):shutil.copyfile(f,dest/f.name)
    for f in (ROOT/'source').glob('*.py'):shutil.copyfile(f,dest/f.name)
    shutil.copyfile(ROOT.parents[2]/'regime-detection/src/portfolio_regime/risk_math.py',dest/'risk_math.py')
    main=combined_main();(dest/'main.py').write_text(main)
    p=dest/'selection_engine.py';s=p.read_text();s=replace_once(s,
        "        self.algorithm.pending = {symbols[name]: float(w) for name, w in weights.items()}",
        "        base_weights={symbols[name]:float(w) for name,w in weights.items()}\n        self.algorithm._ablation.seed_price_history({symbols[name]:panel[name].dropna() for name in weights.index},work['cutoff'])\n        self.algorithm.pending=self.algorithm._ablation.annual_targets(base_weights,work['cutoff'].date(),{symbols[name]:str(labels.loc[name]) for name in weights.index})")
    p.write_text(s)
    for p in dest.glob('*.py'):
        s=p.read_text().replace('2026-11-30-identity-bridge2',RELEASE);p.write_text(s)
        compile(s,str(p),'exec')
        if p.stat().st_size>=32000:raise RuntimeError('QC source exceeds 32KB: '+str(p))
    files=sorted(dest.glob('*.py'));manifest={'release_id':RELEASE,'baseline_commit':'1c0f892','books':12,
        'requested_window':['2016-10-31','2026-10-30'],'selection_and_allocation':'once per annual decision, shared exactly',
        'native_account':'annual_control','other_accounts':'simulated shadow books, reconciled native control',
        'files':{f.name:{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in files}}
    (dest/'upload_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    probe=probe_source(main)
    compile(probe,str(ROOT/'native_probe.py'),'exec')
    if len(probe.encode())>=32000:raise RuntimeError('QC probe source exceeds 32KB')
    (ROOT/'native_probe.py').write_text(probe)
    bundle=ROOT/'ablation_upload.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.name)
    with zipfile.ZipFile(bundle) as z:
        for f in files:assert z.read(f.name)==f.read_bytes()
    print('Built one shared-selection project:',len(files),'plain-text Python files, twelve books; max file',max(f.stat().st_size for f in files))

if __name__=='__main__':build()
