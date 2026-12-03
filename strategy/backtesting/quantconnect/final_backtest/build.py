"""Build the QuantConnect project for readers to upload from the archived headline project.

Run from the repository root:
    python strategy/backtesting/quantconnect/final_backtest/build.py

Every strategy file is copied unchanged. main.py gains overrides that keep research logs,
audit messages and internal statistics out of QuantConnect's results page, and give the
portfolio-value chart plain names. The calculations are identical to the archived project in
raw_geometry_sizing/upload, which produced the saved results.
"""
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'raw_geometry_sizing' / 'upload'
DEST = HERE / 'upload'
ANCHOR = 'class GlanceHistoricalStrategy(QCAlgorithm):\n'
OVERRIDES = '''    PUBLIC_CHARTS = {'Ablation NAV': 'Portfolio value'}
    PUBLIC_SERIES = {
        'raw_bilgld_35': 'Our strategy (risk-off: 35% stocks, rest in T-bills and gold)',
        'annual_control': 'No risk overlay',
        'raw_bil_15': 'Risk-off: 15% stocks, rest in T-bills',
        'raw_bil_35': 'Risk-off: 35% stocks, rest in T-bills',
        'raw_bil_65': 'Risk-off: 65% stocks, rest in T-bills',
        'raw_bil_85': 'Risk-off: 85% stocks, rest in T-bills',
        'raw_cash_35': 'Risk-off: 35% stocks, rest in cash',
        'raw_gld_35': 'Risk-off: 35% stocks, rest in gold',
        'fixed_bil_84': 'Always 84% stocks, rest in T-bills',
        'SPY matched': 'S&P 500 (SPY)',
    }
    PUBLIC_STATISTICS = {'Research failure': 'Error'}

    def log(self, message):
        pass

    def debug(self, message):
        pass

    def set_runtime_statistic(self, name, value):
        if name in self.PUBLIC_STATISTICS:
            super().set_runtime_statistic(self.PUBLIC_STATISTICS[name], value)

    def plot(self, chart, series, value):
        if chart in self.PUBLIC_CHARTS:
            super().plot(self.PUBLIC_CHARTS[chart], self.PUBLIC_SERIES.get(series, series), value)

'''


def build():
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir()
    files = sorted(p.name for p in SOURCE.glob('*.py'))
    for name in files:
        text = (SOURCE / name).read_text()
        if name == 'main.py':
            if text.count(ANCHOR) != 1:
                raise RuntimeError('main.py no longer defines GlanceHistoricalStrategy once')
            text = text.replace(ANCHOR, ANCHOR + OVERRIDES)
        (DEST / name).write_text(text)
    with zipfile.ZipFile(HERE / 'final_backtest.zip', 'w', zipfile.ZIP_DEFLATED) as bundle:
        for name in files:  # fixed timestamps, so rebuilding gives an identical zip
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            bundle.writestr(info, (DEST / name).read_bytes())
    print(f'wrote {len(files)} files to {DEST} and final_backtest.zip')


if __name__ == '__main__':
    build()
