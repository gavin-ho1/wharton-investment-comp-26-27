"""Short native QC archive probe. Test allocations only; never submits orders."""
from AlgorithmImports import *
import json
from datetime import date
from allocation_capture import AllocationCapture,allocation_record,validate_capture

PROBE_CONFIG={
    'start_date':'2026-02-20','end_date':'2026-02-23','initial_cash':300000,
    'time_zone':'America/New_York','market_ticker':'SPY',
    'weights':{'SPY':0.6999991234567891,'AAPL':0.3000008765432109,'MSFT':0.0},
    'sectors':{'SPY':'Broad Equity (ETF)','AAPL':'Information Technology','MSFT':'Information Technology'},
    'capture':{'transport':'downloadable_insights','source_model':'allocation_archive_v1',
        'period_seconds':60,'max_tag_characters':2000,'max_holdings':500},
}

class AllocationCaptureProbe(QCAlgorithm):
    def initialize(self):
        if self.live_mode:raise RuntimeError('Backtest probe only')
        if set(PROBE_CONFIG)!={'start_date','end_date','initial_cash','time_zone','market_ticker','weights','sectors','capture'}:
            raise ValueError('PROBE_CONFIG missing/unknown keys')
        validate_capture(PROBE_CONFIG['capture'])
        self.log('CONFIG SOURCE: embedded PROBE_CONFIG in allocation_capture_probe.py/main.py '+json.dumps(PROBE_CONFIG,sort_keys=True))
        start=date.fromisoformat(PROBE_CONFIG['start_date']);end=date.fromisoformat(PROBE_CONFIG['end_date'])
        self.set_start_date(start.year,start.month,start.day);self.set_end_date(end.year,end.month,end.day)
        self.set_time_zone(PROBE_CONFIG['time_zone']);self.set_cash(PROBE_CONFIG['initial_cash'])
        self.set_portfolio_construction(NullPortfolioConstructionModel());self.set_execution(NullExecutionModel())
        self.market=self.add_equity(PROBE_CONFIG['market_ticker'],Resolution.MINUTE,fill_forward=False,
            data_normalization_mode=DataNormalizationMode.RAW).symbol
        self.cfg={'decision_dates':[PROBE_CONFIG['start_date']]}
        self.capture=AllocationCapture(self,PROBE_CONFIG['capture'],Insight,InsightDirection.FLAT)
        self._seeded=False;self._orders=0

    def on_data(self,data):
        if self._seeded or self.market not in data.bars:return
        symbols={t:Symbol.create(t,SecurityType.EQUITY,Market.USA) for t in PROBE_CONFIG['weights']}
        record=allocation_record({symbols[t]:w for t,w in PROBE_CONFIG['weights'].items()},
            {symbols[t]:s for t,s in PROBE_CONFIG['sectors'].items()},self.time.date(),self.time)
        self.capture.save(record);self.capture.save(record)
        self._seeded=True

    def on_order_event(self,event):self._orders+=1

    def on_end_of_algorithm(self):
        if (not self._seeded or len(self.capture.saved)!=1 or self.capture.emitted!=4
                or self._orders!=0 or self.portfolio.invested
                or abs(float(self.portfolio.total_portfolio_value)-PROBE_CONFIG['initial_cash'])>0.000001):
            raise RuntimeError('Allocation capture probe failed acceptance/no-trade checks')
        self.set_runtime_statistic('Allocation capture probe','PASS: 4 packets accepted; download Insights to verify persistence')
        self.log('PASS: exact and zero weights accepted once; no trades. Verify downloaded Insights with extract_allocations.py.')
