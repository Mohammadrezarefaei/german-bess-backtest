# German BESS day-ahead backtest

Work sample by Max Refaei: what does a 10 MW / 20 MWh battery actually
earn in the German day-ahead market when dispatch is decided on a price
forecast instead of perfect foresight?

![Cumulative net margin](figures/cumulative_margin.png)

## Headline result (2025, DE-LU day-ahead)

| Strategy | Gross | Degradation | Net | Capture | Cycles/yr |
|---|---|---|---|---|---|
| Perfect foresight (upper bound) | EUR 690,208 | EUR 141,831 | EUR 548,378 | 100% | 443 |
| Daily re-optimisation, realised prices | EUR 690,737 | EUR 141,831 | EUR 548,363 | 100% | 443 |
| Rolling forecast (tradable) | EUR 609,808 | EUR 146,002 | EUR 463,142 | 84% | 456 |

Net = gross trading margin − degradation cost ± terminal-energy
adjustment (end-of-year SoC valued at the mean price, so strategies are
comparable). The tradable strategy earns **EUR 46,314/MW** net and
captures **84%** of the perfect-foresight bound. Almost none of the gap
is horizon length — daily re-optimisation with realised prices captures
100% — it is forecast error. That is the single most useful number in
this repo: it prices the value of a better price forecast at roughly
EUR 85k/yr for this asset.

One-page summary: [`german-bess-backtest-one-pager.pdf`](german-bess-backtest-one-pager.pdf)

## Asset and market assumptions

- 10 MW / 20 MWh, usable SoC window 10–90% (16 MWh usable)
- One-way efficiency 93% (86.5% round trip)
- Degradation valued at EUR 20/MWh discharged (sensitivity below)
- Hourly DE-LU day-ahead prices, calendar 2025; mean EUR 89/MWh,
  min EUR −250/MWh, max EUR 583/MWh, 576 negative-price hours
- Quarter-hourly prices (DE-LU day-ahead moved to 15-minute products in
  October 2025) are averaged to hourly so the year has one resolution

## Method

Dispatch is a linear program (HiGHS via `scipy.optimize.linprog`):
charge, discharge and stored energy per hour, energy balance with
efficiency losses, power and SoC limits, degradation cost in the
objective. No binary charge/discharge indicator: with efficiency losses
and a positive degradation cost, simultaneous charge and discharge at a
single price is never profitable, so the LP relaxation is exact here
(a test asserts this). A binary becomes necessary once reserve
products or must-run constraints enter.

Three strategies, same asset, same prices, same starting SoC:

1. **Perfect foresight** — one LP over the full year. Upper bound only.
2. **Daily perfect** — re-optimise each delivery day over a two-day
   horizon with realised prices, implement day one. Isolates the cost
   of a short horizon.
3. **Rolling forecast** — same rolling scheme, but the plan is built on
   a lag-based forecast using only information published before
   day-ahead gate closure:
   `forecast(t) = 0.4·price(t−24/48h) + 0.6·price(t−168h)`.
   Implemented dispatch is settled at realised prices.
   Forecast MAE EUR 26.0/MWh, RMSE EUR 38.4/MWh, bias +EUR 0.1/MWh.

Delivery days are Europe/Berlin local days (23/25-hour DST days handled).
Energy left at each horizon end is valued at the mean plan price so the
optimiser does not dump the battery at the horizon boundary.

## Degradation sensitivity (rolling forecast)

| Degradation EUR/MWh | Net EUR/yr | Cycles/yr |
|---|---|---|
| 0 | 640,970 | 729 |
| 10 | 547,885 | 531 |
| 20 | 463,142 | 456 |
| 30 | 390,981 | 382 |
| 40 | 329,751 | 336 |

Ignoring degradation overstates value by ~39% and nearly doubles
cycling. Any revenue claim without a degradation assumption is not
comparable.

## What this does not claim

Gross of exchange fees, grid charges, imbalance costs and availability
losses. No intraday re-trading, no FCR/aFRR stacking, no bid-curve or
volume risk, no availability outages. The forecast is a transparent
benchmark, not a production model. Next steps: intraday
re-optimisation, reserve-market co-optimisation with binary commitment,
and a learned forecast with prediction intervals feeding a stochastic
dispatch.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/fetch_data.py     # optional; data/ already contains the CSV
python scripts/run_backtest.py   # results/, figures/, one-page PDF
python -m pytest -q              # or: python -m unittest discover -s tests
```

Docker:

```bash
docker build -t bess-backtest .
docker run bess-backtest                                  # tests
docker run bess-backtest python scripts/run_backtest.py   # reproduce
```

## Layout

```
src/bess_backtest/   config, data, forecast, model (LP), backtest, plots, report
scripts/             fetch_data.py, run_backtest.py
tests/               model constraints, energy balance, forecast, upper bound
data/                hourly DE-LU prices (CSV)
results/             summary, sensitivity, dispatch per strategy, meta
figures/             cumulative margin, example week, forecast MAE
```

## Data source

Day-ahead prices: Bundesnetzagentur | SMARD.de via the Fraunhofer ISE
Energy-Charts API (`api.energy-charts.info`, bidding zone DE-LU),
licensed CC BY 4.0.
