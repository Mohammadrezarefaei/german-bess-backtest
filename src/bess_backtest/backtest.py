"""Three strategies on the same price series and asset:

1. perfect_foresight  - one LP over the whole year with realised prices,
                        terminal SoC >= initial SoC. Upper bound, not a
                        tradable strategy.
2. daily_perfect      - re-optimised each delivery day with realised
                        prices (two-day horizon, implement day one).
                        Shows the cost of a short horizon alone.
3. rolling_forecast   - re-optimised each delivery day on the lag-based
                        forecast, implemented dispatch settled at
                        realised prices. This is the tradable benchmark.

Delivery days are Europe/Berlin local days, so DST transition days have
23 or 25 hourly intervals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BatteryConfig
from .forecast import make_forecast
from .model import optimise_dispatch, settle


def _rolling(prices: pd.Series, cfg: BatteryConfig, use_forecast: bool,
             eval_start: pd.Timestamp):
    soc = cfg.initial_soc_mwh
    frames = []
    forecast_rows = []
    day = eval_start.normalize()
    last_day = prices.index.max().normalize()
    while day <= last_day:
        next_day = pd.Timestamp(day.date() + pd.Timedelta(days=1),
                                tz=prices.index.tz)
        day_after = pd.Timestamp(day.date() + pd.Timedelta(days=2),
                                 tz=prices.index.tz)
        horizon = prices.loc[day:day_after - pd.Timedelta(hours=1)]
        implement_hours = len(prices.loc[day:next_day - pd.Timedelta(hours=1)])
        # On the final day the horizon is one day; pad by repeating it so
        # the optimiser still sees a second day and does not dump energy.
        actual = horizon.to_numpy(dtype=float)
        if len(actual) < 2 * implement_hours:
            actual = np.concatenate([actual, actual])[: 2 * implement_hours]
        if use_forecast:
            history = prices.loc[:day - pd.Timedelta(hours=1)]
            plan_prices = make_forecast(history, len(actual))
            forecast_rows.append(
                pd.DataFrame(
                    {
                        "timestamp": horizon.index[:implement_hours],
                        "forecast_eur_mwh": plan_prices[:implement_hours],
                        "actual_eur_mwh": actual[:implement_hours],
                    }
                )
            )
        else:
            plan_prices = actual
        # Value energy left at horizon end at the mean plan price so the
        # optimiser does not dump the battery at the horizon boundary.
        salvage = max(float(np.mean(plan_prices)), 0.0) * cfg.eta_discharge
        plan = optimise_dispatch(
            plan_prices, cfg, initial_soc_mwh=soc,
            salvage_eur_per_mwh_stored=salvage,
        )
        implemented = plan.iloc[:implement_hours].copy()
        implemented.index = horizon.index[:implement_hours]
        implemented["price_eur_mwh"] = actual[:implement_hours]
        frames.append(implemented)
        soc = float(implemented["soc_mwh"].iloc[-1])
        day = next_day
    dispatch = pd.concat(frames)
    forecasts = pd.concat(forecast_rows) if forecast_rows else None
    return dispatch, forecasts


def run_all(prices: pd.Series, cfg: BatteryConfig, warmup_days: int = 14) -> dict:
    """`prices`: hourly Europe/Berlin series starting at a local midnight;
    the first `warmup_days` local days are forecast warm-up only, so every
    strategy enters the evaluation window at the same initial SoC."""
    cfg.validate()
    if prices.index.tz is None:
        raise ValueError("price index must be timezone-aware")
    eval_start = pd.Timestamp(
        prices.index.min().date() + pd.Timedelta(days=warmup_days),
        tz=prices.index.tz,
    )
    eval_prices = prices.loc[eval_start:]
    if len(eval_prices) < 48:
        raise ValueError("evaluation window too short")

    perfect_dispatch = optimise_dispatch(
        eval_prices.to_numpy(dtype=float), cfg,
        terminal_soc_min_mwh=cfg.initial_soc_mwh,
    )
    perfect_dispatch.index = eval_prices.index
    perfect = settle(perfect_dispatch, eval_prices.to_numpy(dtype=float), cfg)

    daily_dispatch, _ = _rolling(prices, cfg, use_forecast=False,
                                 eval_start=eval_start)
    daily = settle(daily_dispatch, daily_dispatch["price_eur_mwh"].to_numpy(), cfg)

    fc_dispatch, forecasts = _rolling(prices, cfg, use_forecast=True,
                                      eval_start=eval_start)
    rolling = settle(fc_dispatch, fc_dispatch["price_eur_mwh"].to_numpy(), cfg)
    forecasts = forecasts.reset_index(drop=True)

    # Terminal-energy adjustment: strategies end the year at different
    # SoC. Credit/debit the difference vs initial SoC at the mean
    # evaluation price (times discharge efficiency) so net margins are
    # comparable and perfect foresight remains an upper bound.
    mean_price = float(eval_prices.mean())
    for result, dispatch in (
        (perfect, perfect_dispatch),
        (daily, daily_dispatch),
        (rolling, fc_dispatch),
    ):
        delta_soc = float(dispatch["soc_mwh"].iloc[-1]) - cfg.initial_soc_mwh
        adj = delta_soc * cfg.eta_discharge * mean_price
        result["terminal_energy_adjustment_eur"] = adj
        result["net_margin_eur"] += adj

    err = forecasts["forecast_eur_mwh"] - forecasts["actual_eur_mwh"]
    forecast_metrics = {
        "mae_eur_mwh": float(err.abs().mean()),
        "rmse_eur_mwh": float(np.sqrt((err**2).mean())),
        "bias_eur_mwh": float(err.mean()),
    }
    summary = pd.DataFrame(
        {
            "perfect_foresight": perfect,
            "daily_perfect": daily,
            "rolling_forecast": rolling,
        }
    ).T
    summary["net_eur_per_mw_year"] = summary["net_margin_eur"] / cfg.power_mw
    summary["capture_rate_vs_perfect"] = (
        summary["net_margin_eur"] / perfect["net_margin_eur"]
    )
    return {
        "summary": summary,
        "forecast_metrics": forecast_metrics,
        "dispatch": {
            "perfect_foresight": perfect_dispatch,
            "daily_perfect": daily_dispatch,
            "rolling_forecast": fc_dispatch,
        },
        "forecasts": forecasts,
        "eval_prices": eval_prices,
    }
