"""Transparent price forecast used for the rolling-horizon strategy.

Forecast for delivery day D, made before day-ahead gate closure on D-1:
the latest published delivery day is D-1, so lags of 24 h and 168 h
relative to D are legitimate information. For the second horizon day
(D+1) the 24 h lag is not yet published, so a 48 h lag is used instead.

    forecast(t) = 0.4 * price(t - lag_short) + 0.6 * price(t - 168h)

This is a deliberately simple, auditable benchmark. It is not presented
as a state-of-the-art forecasting model; the point of the work sample is
to measure how much dispatch value a realistic forecast error destroys
relative to perfect foresight.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_forecast(history: pd.Series, horizon_hours: int = 48) -> np.ndarray:
    """Forecast the next `horizon_hours` after the end of `history`.

    `history` is an hourly price series whose last timestamp is the last
    published delivery hour (end of D-1). Returns forecasts for D and D+1.
    """
    if len(history) < 168 + horizon_hours:
        raise ValueError("need at least 168 + horizon hours of history")
    values = history.to_numpy(dtype=float)
    out = np.empty(horizon_hours)
    for h in range(horizon_hours):
        # target index relative to end of history: values[-1] is hour -1
        lag_week = values[-168 + h] if h < 168 else values[h - 168]
        if h < 24:
            lag_short = values[-24 + h]
        else:
            lag_short = values[-48 + h]  # D prices not published yet
        out[h] = 0.4 * lag_short + 0.6 * lag_week
    return out
