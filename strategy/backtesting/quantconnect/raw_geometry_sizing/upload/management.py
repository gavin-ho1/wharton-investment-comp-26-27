"""Annual selection is frozen; only portfolio management changes between experiments."""
import json,math
from datetime import date
import numpy as np
import pandas as pd
from risk_math import portfolio_volatility,volatility_scale,fit_hmm_last_probability,geometry_measure,regime_scale
from overlay_models import METHODS,advanced_review
from sizing_config import CONFIG as SIZING_CONFIG
from sizing_rules import validate_config,portfolio_targets
validate_config(SIZING_CONFIG)
RULES={p["name"]:p for p in SIZING_CONFIG["policies"]}

RELEASE_ID = '2026-12-03-raw-sizing3-gold'

KEYS=set('name quarterly_rebalance risk_method quarter_months review_frequency parking_ticker minimum_scale_change signal_lag history_extra_calendar_days history_calendar_multiplier volatility_window target_volatility minimum_risk_scale regime_risk_scale hmm_observations hmm_max_iterations hmm_tolerance hmm_variance_floor hmm_density_floor hmm_initial_stay hmm_transition_stay_prior hmm_transition_switch_prior hmm_enter_probability hmm_exit_probability geometry_tickers geometry_window geometry_reference_windows geometry_enter_quantile geometry_exit_quantile geometry_eigenvalue_floor geometry_normalization portfolio_hmm_return_source portfolio_geometry_source window_policy'.split())
KEYS.update({'signal_history_recovery','signal_recovery_max_sessions_per_symbol','missing_signal_policy'})
MODES={'annual_control': (False, 'none'), 'raw_bil_00': (False, 'geometry_raw'), 'raw_bil_15': (False, 'geometry_raw'), 'raw_bil_35': (False, 'geometry_raw'), 'raw_bil_50': (False, 'geometry_raw'), 'raw_bil_65': (False, 'geometry_raw'), 'raw_bil_85': (False, 'geometry_raw'), 'raw_cash_00': (False, 'geometry_raw'), 'raw_cash_15': (False, 'geometry_raw'), 'raw_cash_35': (False, 'geometry_raw'), 'raw_cash_50': (False, 'geometry_raw'), 'raw_cash_65': (False, 'geometry_raw'), 'raw_cash_85': (False, 'geometry_raw'), 'fixed_bil_35': (False, 'none'), 'fixed_bil_65': (False, 'none'), 'fixed_bil_84': (False, 'none'), 'raw_bilgld_35': (False, 'geometry_raw'), 'raw_gld_35': (False, 'geometry_raw')}


def validate_experiment(c):
    if not isinstance(c,dict):raise ValueError('EXPERIMENT must be a dictionary')
    if set(c)!=KEYS:raise ValueError('EXPERIMENT missing='+str(sorted(KEYS-set(c)))+' unknown='+str(sorted(set(c)-KEYS)))
    if c['name'] not in MODES or (c['quarterly_rebalance'],c['risk_method'])!=MODES[c['name']]:
        raise ValueError('EXPERIMENT name/quarterly/risk_method combination is not a frozen experiment')
    for k in ['quarterly_rebalance']:
        if type(c[k]) is not bool:raise ValueError(k+' must be boolean')
    if c['quarter_months']!=[1,4,7,10]:raise ValueError('quarter_months must be [1,4,7,10] for October annual formations')
    if c['review_frequency']!='month_end' or c['signal_lag']!='exclude_decision_session':raise ValueError('Unknown decision timing')
    if c['parking_ticker']!='BIL':raise ValueError('Frozen experiments park in BIL')
    if c['geometry_normalization']!='per_dimension' or c['portfolio_hmm_return_source']!='unscaled_current_target_weights' or c['portfolio_geometry_source']!='target_weight_sector_sleeves':
        raise ValueError('Unknown portfolio regime measurement definition')
    if c['geometry_tickers']!=['XLB','XLE','XLF','XLI','XLK','XLP','XLU','XLV','XLY']:
        raise ValueError('Geometry requires the same fixed nine sector ETFs')
    if c['window_policy']!='report_actual_without_claiming_requested_completion':raise ValueError('Unknown window policy')
    if c['signal_history_recovery']!='daily_then_hourly_exact_close':raise ValueError('Unknown signal_history_recovery')
    if c['missing_signal_policy'] not in {'stop','retain_previous_scale_and_flag'}:raise ValueError('Unknown missing_signal_policy')
    if type(c['signal_recovery_max_sessions_per_symbol']) is not int or not 1<=c['signal_recovery_max_sessions_per_symbol']<=5:
        raise ValueError('signal_recovery_max_sessions_per_symbol must be an explicit integer from 1 to 5')
    for k in ['history_extra_calendar_days','volatility_window','hmm_observations','hmm_max_iterations','geometry_window','geometry_reference_windows']:
        if type(c[k]) is not int or c[k]<2:raise ValueError(k+' must be integer >= 2')
    for k in ['minimum_scale_change','history_calendar_multiplier','target_volatility','minimum_risk_scale','regime_risk_scale',
              'hmm_tolerance','hmm_variance_floor','hmm_density_floor','hmm_initial_stay',
              'hmm_transition_stay_prior','hmm_transition_switch_prior','hmm_enter_probability','hmm_exit_probability',
              'geometry_enter_quantile','geometry_exit_quantile','geometry_eigenvalue_floor']:
        v=c[k]
        if isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or v<=0:raise ValueError(k+' must be finite and positive')
    for k in ['minimum_scale_change','target_volatility','minimum_risk_scale','regime_risk_scale','hmm_tolerance','hmm_variance_floor',
              'hmm_density_floor','hmm_initial_stay','hmm_enter_probability','hmm_exit_probability','geometry_enter_quantile','geometry_exit_quantile','geometry_eigenvalue_floor']:
        if c[k]>=1:raise ValueError(k+' must be strictly below 1')
    if c['history_calendar_multiplier']<=1:raise ValueError('history_calendar_multiplier must exceed 1')
    if not c['hmm_exit_probability']<c['hmm_enter_probability']:raise ValueError('HMM hysteresis probabilities must be ordered')
    if not c['geometry_enter_quantile']<c['geometry_exit_quantile']:raise ValueError('Geometry hysteresis quantiles must be ordered')
    if c['geometry_window']<=len(c['geometry_tickers']) or c['hmm_observations']<252 or c['geometry_reference_windows']<252:
        raise ValueError('Insufficient frozen model training/window dimensions')
    return c


def session_close_history(algorithm,symbol,dates,cutoff,resolution,normalization,bar_type):
    """Recover only actual terminal hourly bars; use the same as-of scale as daily history."""
    dates=sorted(set(pd.Timestamp(day).date() for day in dates));end=pd.Timestamp(cutoff)
    if not dates or any(day>=end.date() for day in dates):raise ValueError('Recovery dates must precede decision cutoff')
    closes={day:algorithm.securities[symbol].exchange.hours.get_next_market_close(pd.Timestamp(day).to_pydatetime(),False) for day in dates}
    if any(pd.Timestamp(close).date()!=day for day,close in closes.items()):raise RuntimeError('Recovery requested a non-session date')
    # End at the decision cutoff, not gap day+1: SCALED_RAW must use the same
    # split-adjustment reference as the daily series being repaired.
    bars=algorithm.history[bar_type](symbol,pd.Timestamp(dates[0]).to_pydatetime(),end.to_pydatetime(),resolution,
        fill_forward=False,data_normalization_mode=normalization)
    found={}
    for bar in bars:
        stamp=pd.Timestamp(bar.end_time)
        if stamp>=end:raise RuntimeError('Hourly signal recovery returned future/decision-session data')
        day=stamp.date()
        if day not in closes or stamp!=pd.Timestamp(closes[day]):continue
        if str(bar.symbol.id)!=str(symbol.id):raise RuntimeError('Hourly signal recovery changed security identity')
        if bar.is_fill_forward:continue
        price=float(bar.close);volume=float(bar.volume)
        if not math.isfinite(price) or price<=0 or not math.isfinite(volume) or volume<=0:continue
        key=pd.Timestamp(day)
        if key in found:raise RuntimeError('Duplicate terminal hourly bars in signal recovery')
        found[key]=price
    return found


class SignalDataUnavailable(RuntimeError):
    """An observed history window remains incomplete after recovery, not a model failure."""


class ManagementController:
    def __init__(self,algorithm,cfg,history,parking,signal_symbols):
        self.a=algorithm;self.cfg=validate_experiment(cfg);self.history=history
        self.parking=parking;self.signal_symbols=signal_symbols
        self.base_weights={};self.sectors={};self.scale=1.;self.risk_off=False;self.reviewed_date=None
        self.decisions=[];self.executions=[];self.targets=[];self.retirements=[];self.migrations=0
        self.extra_submitted=0;self.missed_reviews=[];self.last_attempt_date=None

    def _panel(self,symbols,observations,cutoff):
        context='book='+self.cfg['name']+' method='+self.cfg['risk_method']+' cutoff='+str(cutoff)
        try:prices=self.history(symbols,observations+1,cutoff)
        except SignalDataUnavailable as exc:raise SignalDataUnavailable('Signal history failure '+context+': '+str(exc)) from exc
        except Exception as exc:raise RuntimeError('Signal history failure '+context+': '+str(exc)) from exc
        market=self.a.market
        if market not in prices:raise SignalDataUnavailable('Signal history missing benchmark calendar '+context)
        idx=prices[market].index[-(observations+1):]
        if len(idx)!=observations+1:raise SignalDataUnavailable('Insufficient canonical signal history '+context)
        if any(pd.Timestamp(d).date()>=cutoff for d in idx):raise RuntimeError('Signal uses decision-day or future history')
        missing=[str(s.id) for s in symbols if s not in prices]
        if missing:raise SignalDataUnavailable('Missing signal symbols '+context+' '+str(missing))
        panel=pd.DataFrame({s:pd.to_numeric(prices[s].reindex(idx),errors='coerce') for s in symbols})
        if panel.isna().any().any() or not np.isfinite(panel.to_numpy()).all() or (panel<=0).any().any():
            details=[]
            for s in symbols:
                bad=panel[s].isna()|~np.isfinite(panel[s])|(panel[s]<=0)
                if bad.any():details.append(str(s.id)+' dates='+','.join(str(d.date()) for d in panel.index[bad][:5]))
            raise SignalDataUnavailable('Missing/corrupted aligned signal history '+context+'; '+'; '.join(details))
        return panel.pct_change(fill_method=None).iloc[1:]

    def attempt_review(self,cutoff,kind):
        if self.last_attempt_date==cutoff:return False
        try:changed=self._review(cutoff)
        except SignalDataUnavailable as exc:
            if self.cfg['missing_signal_policy']=='stop' or self.reviewed_date is None:raise
            self.last_attempt_date=cutoff
            record={'date':str(cutoff),'kind':kind,'last_valid_review':str(self.reviewed_date),
                'scale_retained':self.scale,'risk_off_retained':self.risk_off,'reason':str(exc)}
            self.missed_reviews.append(record)
            self.a.set_runtime_statistic('Research missed reviews',str(len(self.missed_reviews))+'; retained scale '+format(self.scale,'.6g'))
            return False
        self.last_attempt_date=cutoff
        return changed

    def _review(self,cutoff):
        rule=RULES[self.cfg['name']];old=self.scale;extra={}
        if rule['kind']=='raw':
            key=(str(cutoff),tuple(sorted((str(s.id),float(w),self.sectors[s])
                for s,w in self.base_weights.items() if s!=self.parking)))
            cache=self.a.raw_signal_cache
            if key not in cache:
                _,_,stats=advanced_review(self,cutoff)
                cache[key]=stats
            extra=dict(cache[key]);score=extra['score']
            self.risk_off=(score<extra['exit_threshold'] if self.risk_off else score<=extra['entry_threshold'])
            new=rule['retention'] if self.risk_off else 1.
        else:
            self.risk_off=False;new=rule['retention']
        self.reviewed_date=cutoff
        if abs(new-old)>=self.cfg['minimum_scale_change'] or rule['kind']!='raw':self.scale=new
        self.decisions.append({'decision_date':str(cutoff),'history_before':str(cutoff),
            'method':self.cfg['risk_method'],'scale':self.scale,'proposed_scale':new,
            'risk_off':self.risk_off,'parking':rule['parking'],**extra})
        self.a.set_runtime_statistic('Research reviews',str(len(self.decisions)))
        return abs(self.scale-old)>=self.cfg['minimum_scale_change']

    def weights(self):
        if not self.base_weights:raise RuntimeError('No annual allocation to manage')
        return portfolio_targets(self.base_weights,self.scale,self.parking,RULES[self.cfg['name']]['parking'],
            self.a.gold,SIZING_CONFIG['gold_parking']['gold_share'])

    def annual_targets(self,weights,cutoff):
        if abs(sum(weights.values())-1)>1e-8 or any(w<0 or not math.isfinite(w) for w in weights.values()):
            raise RuntimeError('Invalid annual management targets')
        self.base_weights={s:w for s,w in weights.items() if w>0}
        self.attempt_review(cutoff,'annual')
        self.a.pending_kind='annual'
        self.targets.append({'date':str(cutoff),'kind':'annual','weights':{str(s.id):float(w) for s,w in weights.items()}})
        return self.weights()

    def after_close(self,day,next_session):
        if not self.base_weights or next_session.month==day.month or next_session>date.fromisoformat(self.a.cfg['end_date']):return
        if self.a.pending is not None or self.a._formation_work is not None:return
        quarterly=self.cfg['quarterly_rebalance'] and day.month in self.cfg['quarter_months']
        changed=False
        if self.cfg['risk_method']!='none' and self.reviewed_date!=day:changed=self.attempt_review(day,'monthly')
        if not quarterly and not changed:return
        self.a.pending=self.weights();self.a.pending_kind='quarterly' if quarterly else 'risk'
        self.a.formation_date=day
        self.a.set_runtime_statistic('Research pending',self.a.pending_kind+' '+str(day))

    def executed(self,kind,when):
        if kind!='annual':self.extra_submitted+=1
        self.executions.append({'time':str(when),'kind':kind,'scale':self.scale})
        self.a.set_runtime_statistic('Research extra rebalances',str(self.extra_submitted))
        self.a.set_runtime_statistic('Research pending','none')

    def retire(self,symbol,when):
        if symbol not in self.base_weights:return
        weight=self.base_weights.pop(symbol)
        self.sectors.pop(symbol,None);self.sectors[self.parking]='Treasury parking'
        self.base_weights[self.parking]=(self.base_weights[self.parking] if self.parking in self.base_weights else 0.)+weight
        self.retirements.append({'time':str(when),'sid':str(symbol.id),'base_weight':weight})
        # No automatic purchase here. Native settlement stays cash until the next
        # rule-authorized execution; no replacement stock is selected.
        if self.a.pending is not None and symbol in self.a.pending:
            w=self.a.pending.pop(symbol)
            self.a.pending[self.parking]=(self.a.pending[self.parking] if self.parking in self.a.pending else 0.)+w

    def migrate(self,source,target):
        if source in self.sectors:self.sectors[target]=self.sectors.pop(source)
        if source in self.base_weights:
            self.base_weights[target]=(self.base_weights[target] if target in self.base_weights else 0.)+self.base_weights.pop(source)
        if self.a.pending is not None and source in self.a.pending:
            self.a.pending[target]=(self.a.pending[target] if target in self.a.pending else 0.)+self.a.pending.pop(source)
        self.migrations+=1
