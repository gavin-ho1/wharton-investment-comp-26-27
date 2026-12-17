# 2026–2027 Wharton Investment Competition Codebase 

**Looking for last year's Hotchkiss semifinalist codebase? That repo is available [here](https://github.com/gavin-ho1/wharton-investment-comp-25-26).**

<a href="tracking/results/performance.svg?raw=true">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="tracking/results/performance-dark.svg">
  <img alt="Strategy performance since purchase" src="tracking/results/performance.svg">
</picture>
</a>

Click the chart to open the interactive version, then hover over it to see each day's returns
and portfolio values.

> [!NOTE]
> The chart updates after every trading day starting from our purchase on November 6,
> 2026. With only weeks of data, statistics like the Sharpe ratio, alpha and the
> probabilistic Sharpe ratio (PSR) are not reliable, and they won't be until we have
> several years of returns. For now they are only a comparison against the S&P 500.


## About

This repository contains the stock selection, portfolio allocation, risk overlay,
backtesting and projection code used by The Hotchkiss School's team, GLANCE LLC, in the
2026–2027 [Wharton Global High School Investment Competition](https://globalyouth.wharton.upenn.edu/competitions/investment-competition/).

## Citation and Use in Research or Competitions

This project is released under the MIT License.

While the license permits unrestricted use, modification, and redistribution,
appropriate attribution is strongly requested when this work is used in:

- academic research papers or coursework
- competitions (including investment or finance competitions)
- forking or adapting this repository for future entries in this or other competitions
- derivative models or trading/portfolio systems
- public reports, publications, or presentations

If you use this codebase, please cite it as:

```bibtex
@misc{glance_wharton_investment_competition_2027,
  author = {Ho, Gavin and Wang, Alex and Keyoung, Ethan and Pastella, Liam},
  title = {Wharton Investment Competition Codebase 2026--2027},
  year = {2026},
  url = {https://github.com/gavin-ho1/wharton-investment-comp-26-27}
}
```

Attribution helps ensure transparency and traceability of quantitative methods used in
competition and research contexts.

## How it works

Each stage of the pipeline has its own folder under `strategy/`:

- **Stock and ETF selection** ([`factor-models`](strategy/factor-models)): stocks are scored on
  fundamentals and quantitative measures; ETFs on Fama–French five-factor and momentum
  regressions (Fama and French, 2015; Carhart, 1997)
- **Sector weights** ([`sector-allocation`](strategy/sector-allocation)): Entropy Pooling
  (Meucci, 2008)
- **Asset weights** ([`asset-allocation`](strategy/asset-allocation)): Jorion's Bayes-Stein
  expected returns (Jorion, 1986), Ledoit–Wolf shrunk correlations (Ledoit and Wolf, 2004)
  and a joint max-Sharpe optimizer
- **Regime detection** ([`regime-detection`](strategy/regime-detection)): portfolio geometry,
  our own measure of how tightly the sector sleeves move together, related to the
  absorption ratio (Kritzman et al., 2011)
- **Backtest** ([`backtesting`](strategy/backtesting)): rebuilds the portfolio at each annual
  decision date using only data available then. We ran it on QuantConnect, which provides
  historical fundamentals such as earnings as they were reported at the time, along with
  data on companies that were later delisted. Moving today's holdings back six years would test stocks picked
  with knowledge of how they turned out, and would leave out companies that failed along
  the way. The risk-overlay settings were chosen with the full history in view, and the
  gold allocation was reconstructed from the saved risk-off dates.
- **Projections** ([`projections`](strategy/projections)): we compared several Monte Carlo
  models on out-of-sample forecasts, including Gaussian, Bates jump-diffusion (Bates, 1996)
  and regime-switching Student-t (Hamilton, 1989). We use Bates because its forecasts were among
  the most accurate (the lowest forecast error for the S&P 500 one year ahead), it
  models sudden losses, and it gives the most conservative projections.

[`strategy/shared`](strategy/shared) contains code and data shared between stages.
[`results`](results) holds model comparisons and the figures behind the report, and
[`tracking`](tracking) holds the live record shown above.

## Setup

Python 3.12+. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```sh
python strategy/sector-allocation/run.py --config strategy/sector-allocation/config.yaml
python strategy/asset-allocation/run.py --config strategy/asset-allocation/config.yaml
cd strategy/projections
python -m portfolio_mc.research.forecast_rebalance audit --config configs/current_asset_forecast.yaml
python -m portfolio_mc.research.geometry_forecast --config configs/current_geometry_forecast.yaml
```

To reproduce results:

```sh
python strategy/sector-allocation/run.py --config strategy/sector-allocation/configs/submitted.yaml
python strategy/asset-allocation/run.py --config strategy/asset-allocation/configs/submitted.yaml
python strategy/asset-allocation/diversification/calculate.py --config strategy/asset-allocation/diversification/config.yaml
(cd strategy/projections && python -m portfolio_mc.research.forecast_rebalance audit --config configs/corrected_joint_forecast.yaml)
(cd strategy/projections && python -m portfolio_mc.research.geometry_forecast --config configs/geometry_droptech_gold_6y.yaml)
python strategy/backtesting/quantconnect/raw_geometry_sizing/gold_reconstruction.py --config strategy/backtesting/quantconnect/raw_geometry_sizing/research/gold_reconstruction/config.json
python strategy/backtesting/quantconnect/raw_geometry_sizing/latest_window.py --config strategy/backtesting/quantconnect/raw_geometry_sizing/research/gold_reconstruction/six_year_window_config.json
python results/report/build_report_data.py --check
python strategy/backtesting/significance.py --config strategy/backtesting/significance.yaml
```

The backtest itself runs on QuantConnect. To rerun it, create a QuantConnect project from the
files in `strategy/backtesting/quantconnect/final_backtest/upload/` (also packed as
`final_backtest.zip`) and run a backtest; QuantConnect supplies the market data. This is the
same code as the archived project in `raw_geometry_sizing/upload/` that produced our results,
with research logs kept out of QuantConnect's results page. QuantConnect's terms don't allow
storing its data here, so the commands above start from our saved QuantConnect results.

`strategy/shared/fetch_factors.py --config strategy/shared/factors.yaml` refreshes the Fama-French factors
for the significance tests.

For stock selection, run `python main.py --tickers List.csv` in
`strategy/factor-models/stock-factor-model/`. For ETF selection, run
`python main.py --csv-in etflist.csv --csv-out rankings.csv` in
`strategy/factor-models/etf-factor-model/`. Both download current data.

## Tests

```sh
pytest strategy/factor-models
pytest strategy/sector-allocation strategy/asset-allocation strategy/regime-detection strategy/projections strategy/backtesting strategy/shared tracking
```

## References

- Bates, D. S. (1996). Jumps and stochastic volatility: Exchange rate processes implicit in
  Deutsche Mark options. *Review of Financial Studies*, 9(1), 69–107.
- Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance*,
  52(1), 57–82.
- Fama, E. F., and French, K. R. (2015). A five-factor asset pricing model. *Journal of
  Financial Economics*, 116(1), 1–22.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time
  series and the business cycle. *Econometrica*, 57(2), 357–384.
- Jorion, P. (1986). Bayes-Stein estimation for portfolio analysis. *Journal of Financial
  and Quantitative Analysis*, 21(3), 279–292.
- Kritzman, M., Li, Y., Page, S., and Rigobon, R. (2011). Principal components as a measure
  of systemic risk. *Journal of Portfolio Management*, 37(4), 112–126.
- Ledoit, O., and Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *Journal of
  Portfolio Management*, 30(4), 110–119.
- Meucci, A. (2008). Fully flexible views: Theory and practice. *Risk*, 21(10), 97–102.
