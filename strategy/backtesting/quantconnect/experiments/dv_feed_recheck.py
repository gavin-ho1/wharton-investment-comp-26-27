"""Short identity/continuation diagnostic. Paste alone as QC main.py.
No orders; alias lookups diagnose data identity, not portfolio selection.
"""
from AlgorithmImports import *
from datetime import date, datetime
from collections import Counter
import json

CONFIG={
    'start_date':'2026-02-20',
    'end_date':'2026-02-26',
    'held_ticker_label':'DV',
    'expected_security_id':'DV R735QTJ8XC9X',
    'comparison_tickers':['ATGE','CVSA','DV'],
    'stream_report_dates':['2026-02-23','2026-02-24','2026-02-25','2026-02-26'],
    'history_report_date':'2026-02-26',
    'clock':'SPY',
    'time_zone':'America/New_York',
    'initial_cash':300000,
    'prime_history':True,
    'prime_history_calendar_days':850,
}


class DVFeedProbe(QCAlgorithm):
    def initialize(self):
        expected={'start_date','end_date','held_ticker_label','expected_security_id','comparison_tickers',
                  'stream_report_dates','history_report_date','clock','time_zone','initial_cash','prime_history','prime_history_calendar_days'}
        if set(CONFIG)!=expected:
            raise ValueError('Probe CONFIG missing='+str(expected-set(CONFIG))+' unknown='+str(set(CONFIG)-expected))
        if type(CONFIG['prime_history']) is not bool or type(CONFIG['prime_history_calendar_days']) is not int or CONFIG['prime_history_calendar_days']<1:raise ValueError('Invalid explicit priming policy')
        self.log('CONFIG SOURCE: embedded CONFIG in dv_feed_recheck.py/main.py')
        self.log('CONFIG '+json.dumps(CONFIG,sort_keys=True))
        if self.live_mode:raise RuntimeError('Diagnostic is backtest only')
        a=date.fromisoformat(CONFIG['start_date']);b=date.fromisoformat(CONFIG['end_date'])
        self.set_start_date(a.year,a.month,a.day);self.set_end_date(b.year,b.month,b.day)
        self.set_time_zone(CONFIG['time_zone']);self.set_cash(CONFIG['initial_cash'])
        self.settings.daily_precise_end_time=True
        exact=Symbol(SecurityIdentifier.parse(CONFIG['expected_security_id']),CONFIG['held_ticker_label'])
        self.asset=self.add_security(exact,Resolution.HOUR,fill_forward=False,
            data_normalization_mode=DataNormalizationMode.RAW).symbol
        if str(self.asset.id)!=CONFIG['expected_security_id']:
            raise RuntimeError('Exact held SID was not preserved')
        self.assets={'held_sid':self.asset}
        for ticker in CONFIG['comparison_tickers']:
            sec=self.add_equity(ticker,Resolution.HOUR,fill_forward=False,
                data_normalization_mode=DataNormalizationMode.RAW)
            if sec is None:raise RuntimeError('Could not subscribe diagnostic alias '+ticker)
            self.assets[ticker]=sec.symbol
        self.clock=self.add_equity(CONFIG['clock'],Resolution.MINUTE,fill_forward=False,
            data_normalization_mode=DataNormalizationMode.RAW).symbol
        for label,symbol in self.assets.items():
            self.log('DV_IDENTITY '+json.dumps({'label':label,'sid':str(symbol.id),
                'same_as_held':symbol==self.asset,'ticker_value':str(symbol.value),
                'security_date':str(symbol.id.date)}))
        self.day_counts={label:Counter() for label in self.assets}
        self.last_stream={label:None for label in self.assets}
        self.history_done=False;self.done_dates=set();self.hist_errors=0
        self.history_primed=False;self.first_reports=set()

    def _history_check(self,label,symbol,cutoff,resolution,resolution_name):
        start=datetime.combine(date.fromisoformat(CONFIG['start_date']),datetime.min.time())
        try:
            bars=list(self.history[TradeBar](symbol,start,cutoff,resolution,
                fill_forward=False,data_normalization_mode=DataNormalizationMode.RAW))
            if any(bar.end_time>=cutoff for bar in bars):
                raise RuntimeError('History endpoint is not before the midnight cutoff')
            counts=Counter(str(bar.end_time.date()) for bar in bars)
            latest=max(bars,key=lambda bar:bar.end_time) if bars else None
            self.log('DV_HISTORY '+json.dumps({'label':label,'sid':str(symbol.id),
                'as_of':str(cutoff.date()),'resolution':resolution_name,'count':len(bars),
                'by_date':dict(sorted(counts.items())),
                'last_end':None if latest is None else str(latest.end_time),
                'last_close':None if latest is None else float(latest.close)},sort_keys=True))
        except Exception as exc:
            self.hist_errors+=1
            self.log('DV_HISTORY_ERROR '+json.dumps({'label':label,'resolution':resolution_name,'error':str(exc)}))

    def on_data(self,data):
        for symbol,event in data.symbol_changed_events.items():
            self.log('DV_SYMBOL_CHANGE '+json.dumps({'time':str(self.time),'sid':str(symbol.id),
                'old_ticker':str(event.old_symbol),'new_ticker':str(event.new_symbol)}))
        for label,symbol in self.assets.items():
            if symbol in data.bars:
                bar=data.bars[symbol]
                if bar.end_time>self.time:raise RuntimeError('Future streaming bar')
                key=(label,str(self.time.date()))
                if str(self.time.date())>='2026-02-23' and key not in self.first_reports:
                    self.first_reports.add(key)
                    self.log('DV_FIRST_BAR '+json.dumps({'label':label,'algorithm_time':str(self.time),'key_sid':str(symbol.id),'bar_sid':str(bar.symbol.id),'bar_ticker':str(bar.symbol.value),'bar_start':str(bar.time),'bar_end':str(bar.end_time),'close':float(bar.close),'volume':float(bar.volume),'fill_forward':bool(bar.is_fill_forward)},sort_keys=True))
                self.day_counts[label][str(self.time.date())]+=1
                self.last_stream[label]=(bar.end_time,float(bar.close))
            if symbol in data.delistings:
                self.log('DV_DELISTING '+json.dumps({'label':label,'time':str(self.time),
                    'type':str(data.delistings[symbol].type)}))
        if self.clock not in data.bars:return
        day=str(self.time.date())
        if not self.history_primed:
            self.history_primed=True
            if CONFIG['prime_history']:
                from datetime import timedelta
                cutoff=datetime.combine(self.time.date(),datetime.min.time())
                history=self.history([self.asset,self.clock],cutoff-timedelta(days=CONFIG['prime_history_calendar_days']),cutoff,Resolution.DAILY,fill_forward=False,data_normalization_mode=DataNormalizationMode.SCALED_RAW)
                self.log('DV_HISTORY_PRIMED '+json.dumps({'cutoff':str(cutoff),'rows':len(history),'normalization':'SCALED_RAW','source_sid':str(self.asset.id)},sort_keys=True))
        if day==CONFIG['history_report_date'] and not self.history_done:
            self.history_done=True
            cutoff=datetime.combine(self.time.date(),datetime.min.time())
            for label,symbol in self.assets.items():
                self._history_check(label,symbol,cutoff,Resolution.HOUR,'hourly')
                self._history_check(label,symbol,cutoff,Resolution.DAILY,'daily')
        midnight=self.time.replace(hour=0,minute=0,second=0,microsecond=0)
        close=self.securities[self.clock].exchange.hours.get_next_market_close(midnight,False)
        if self.time==close and day not in self.done_dates:
            self.done_dates.add(day)
            if day in CONFIG['stream_report_dates']:
                for label,symbol in self.assets.items():
                    sec=self.securities[symbol];last=self.last_stream[label]
                    self.log('DV_STREAM '+json.dumps({'label':label,'date':day,'bars_today':self.day_counts[label][day],
                        'mapped_ticker':str(sec.symbol.value),'last_end':None if last is None else str(last[0]),
                        'last_close':None if last is None else last[1],'is_tradable':bool(sec.is_tradable)}))
            self.set_runtime_statistic('Sessions checked',str(len(self.done_dates)))
            self.set_runtime_statistic('History errors',str(self.hist_errors))

    def on_end_of_algorithm(self):
        complete=str(self.time.date())>=CONFIG['end_date'] and self.history_done
        self.set_runtime_statistic('DV probe','COMPLETE — diagnostic only' if complete else 'INCOMPLETE')
        self.log('DV_PROBE_END '+json.dumps({'date':str(self.time.date()),'sessions':len(self.done_dates),
            'history_errors':self.hist_errors,'by_label':{label:{'last_stream':None if self.last_stream[label] is None else str(self.last_stream[label][0]),
                'bars_total':sum(self.day_counts[label].values())} for label in self.assets}},sort_keys=True))
