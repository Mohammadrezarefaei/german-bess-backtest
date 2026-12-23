"""Load day-ahead prices fetched from the Fraunhofer ISE Energy-Charts API.

Source: api.energy-charts.info, bidding zone DE-LU, data from
Bundesnetzagentur | SMARD.de, CC BY 4.0. Prices are EUR/MWh.
The API returns 15-minute values for recent periods (DE-LU day-ahead
moved to quarter-hourly products in October 2025); we aggregate to
hourly means so the whole evaluation year has one resolution.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pandas as pd

API_URL = "https://api.energy-charts.info/price?bzn=DE-LU&start={start}&end={end}"


def fetch_prices(start: str, end: str) -> pd.Series:
    url = API_URL.format(start=start, end=end)
    req = urllib.request.Request(url, headers={"User-Agent": "bess-backtest/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    idx = pd.to_datetime(payload["unix_seconds"], unit="s", utc=True)
    series = pd.Series(payload["price"], index=idx, name="price_eur_mwh", dtype=float)
    series = series[~series.index.duplicated(keep="first")].sort_index()
    return series


def to_hourly_berlin(series: pd.Series) -> pd.Series:
    hourly = series.resample("1h").mean()
    hourly.index = hourly.index.tz_convert("Europe/Berlin")
    return hourly


def load_csv(path: str | Path) -> pd.Series:
    df = pd.read_csv(path)
    index = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("Europe/Berlin")
    series = pd.Series(
        df["price_eur_mwh"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(index),
        name="price_eur_mwh",
    )
    if series.isna().any():
        raise ValueError(f"{path} contains missing prices")
    return series
