"""Paste as QC main.py with the updated management.py and experiment_config.py.
No orders or strategy performance. Check the exact WDAY session from the error.
"""
from AlgorithmImports import *
from datetime import date,datetime
import json
import pandas as pd
from management import session_close_history,validate_experiment
from experiment_config import EXPERIMENT

PROBE={'start_date':'2022-06-30','end_date':'2022-06-30','daily_start':'2022-06-01',
    'cutoff':'2022-06-30','sessions':['2022-06-15'],'sid':'WDAY VAP9FER7V5GL',
    'ticker':'WDAY','clock':'SPY','initial_cash':300000,'time_zone':'America/New_York'}


class WdaySignalProbe(QCAlgorithm):
    def initialize(self):
        expected={'start_date','end_date','daily_start','cutoff','sessions','sid','ticker','clock','initial_cash','time_zone'}
        if set(PROBE)!=expected:raise ValueError('WDAY probe missing/unknown config keys')
        validate_experiment(EXPERIMENT)
        self.log('CONFIG SOURCE: wday_signal_probe.py/main.py '+json.dumps(PROBE,sort_keys=True))
        self.log('CONFIG SOURCE: experiment_config.py '+json.dumps(EXPERIMENT,sort_keys=True))
        if self.live_mode:raise RuntimeError('Historical data probe only')
        first=date.fromisoformat(PROBE['start_date']);last=date.fromisoformat(PROBE['end_date'])
        self.set_start_date(first.year,first.month,first.day);self.set_end_date(last.year,last.month,last.day)
        self.set_cash(PROBE['initial_cash']);self.set_time_zone(PROBE['time_zone'])
        self.settings.daily_precise_end_time=True
        exact=Symbol(SecurityIdentifier.parse(PROBE['sid']),PROBE['ticker'])
        self.asset=self.add_security(exact,Resolution.HOUR,fill_forward=False,data_normalization_mode=DataNormalizationMode.RAW).symbol
        if str(self.asset.id)!=PROBE['sid']:raise RuntimeError('WDAY exact SID changed')
        self.clock=self.add_equity(PROBE['clock'],Resolution.MINUTE,fill_forward=False,data_normalization_mode=DataNormalizationMode.RAW).symbol
        self.checked=False

    def on_data(self,data):
        if self.checked or self.clock not in data.bars:return
        self.checked=True
        cutoff=datetime.fromisoformat(PROBE['cutoff'])
        if cutoff.date()>self.time.date():raise RuntimeError('Probe attempted future as-of history')
        daily=list(self.history[TradeBar](self.asset,datetime.fromisoformat(PROBE['daily_start']),cutoff,
            Resolution.DAILY,fill_forward=False,data_normalization_mode=DataNormalizationMode.SCALED_RAW))
        wanted=set(PROBE['sessions']);observed={}
        for bar in daily:
            if bar.end_time>=cutoff:raise RuntimeError('Daily probe returned future/decision-session history')
            day=str(bar.end_time.date())
            if day in wanted:observed[day]={'close':float(bar.close),'end':str(bar.end_time),
                'fill_forward':bool(bar.is_fill_forward),'sid':str(bar.symbol.id)}
        recovered=session_close_history(self,self.asset,PROBE['sessions'],date.fromisoformat(PROBE['cutoff']),
            Resolution.HOUR,DataNormalizationMode.SCALED_RAW,TradeBar)
        result={'sid':str(self.asset.id),'as_of':PROBE['cutoff'],'daily_observations':observed,
            'hourly_exact_closes':{str(day.date()):price for day,price in recovered.items()}}
        self.log('WDAY_SIGNAL_HISTORY '+json.dumps(result,sort_keys=True))
        if set(result['hourly_exact_closes'])==wanted:
            self.set_runtime_statistic('WDAY signal probe','PASS — genuine hourly close available')
        elif set(observed)==wanted:
            self.set_runtime_statistic('WDAY signal probe','DAILY AVAILABLE — inspect log; hourly close absent')
        else:
            self.set_runtime_statistic('WDAY signal probe','UNAVAILABLE — daily and exact hourly close missing')
        self.quit('WDAY historical data diagnostic completed; no strategy performance claim')

    def on_end_of_algorithm(self):
        if not self.checked:self.set_runtime_statistic('WDAY signal probe','INCOMPLETE — no history check ran')
