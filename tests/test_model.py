import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bess_backtest.backtest import run_all
from bess_backtest.config import BatteryConfig
from bess_backtest.forecast import make_forecast
from bess_backtest.model import optimise_dispatch, settle


class TestModel(unittest.TestCase):
    def setUp(self):
        self.cfg = BatteryConfig()

    def test_arbitrage_direction(self):
        prices = np.array([10.0] * 6 + [200.0] * 6 + [10.0] * 6 + [200.0] * 6)
        d = optimise_dispatch(prices, self.cfg,
                              terminal_soc_min_mwh=self.cfg.initial_soc_mwh)
        self.assertGreater(d["charge_mw"].iloc[:6].sum(), 0)
        self.assertGreater(d["discharge_mw"].iloc[6:12].sum(), 0)
        result = settle(d, prices, self.cfg)
        self.assertGreater(result["net_margin_eur"], 0)

    def test_constraints_respected(self):
        rng = np.random.default_rng(7)
        prices = rng.normal(90, 60, 24 * 30)
        d = optimise_dispatch(prices, self.cfg)
        self.assertTrue((d["charge_mw"] <= self.cfg.power_mw + 1e-6).all())
        self.assertTrue((d["discharge_mw"] <= self.cfg.power_mw + 1e-6).all())
        self.assertTrue((d["soc_mwh"] >= self.cfg.soc_min_mwh - 1e-6).all())
        self.assertTrue((d["soc_mwh"] <= self.cfg.soc_max_mwh + 1e-6).all())
        # No simultaneous charge/discharge in the LP optimum.
        both = np.minimum(d["charge_mw"], d["discharge_mw"])
        self.assertLess(both.max(), 1e-6)

    def test_energy_balance(self):
        prices = np.linspace(20, 200, 48)
        d = optimise_dispatch(prices, self.cfg)
        soc_prev = np.concatenate([[self.cfg.initial_soc_mwh],
                                   d["soc_mwh"].to_numpy()[:-1]])
        expected = (soc_prev + self.cfg.eta_charge * d["charge_mw"]
                    - d["discharge_mw"] / self.cfg.eta_discharge)
        np.testing.assert_allclose(d["soc_mwh"], expected, atol=1e-5)

    def test_flat_price_no_trade_with_degradation(self):
        prices = np.full(48, 100.0)
        d = optimise_dispatch(prices, self.cfg,
                              terminal_soc_min_mwh=self.cfg.initial_soc_mwh)
        self.assertLess(d["discharge_mw"].sum(), 1e-6)

    def test_higher_degradation_reduces_cycling(self):
        rng = np.random.default_rng(3)
        prices = 90 + 70 * np.sin(np.arange(24 * 14) / 24 * 2 * np.pi)
        cheap = optimise_dispatch(prices, BatteryConfig(
            degradation_eur_per_mwh_discharge=0.0))
        dear = optimise_dispatch(prices, BatteryConfig(
            degradation_eur_per_mwh_discharge=60.0))
        self.assertLessEqual(dear["discharge_mw"].sum(),
                             cheap["discharge_mw"].sum() + 1e-6)

    def test_nan_prices_rejected(self):
        with self.assertRaises(ValueError):
            optimise_dispatch(np.array([1.0, np.nan]), self.cfg)


class TestForecast(unittest.TestCase):
    def test_forecast_uses_only_history(self):
        idx = pd.date_range("2025-01-01", periods=24 * 21, freq="1h",
                            tz="Europe/Berlin")
        history = pd.Series(np.arange(len(idx), dtype=float), index=idx)
        fc = make_forecast(history, 48)
        self.assertEqual(len(fc), 48)
        # h=0: 0.4*price(-24h) + 0.6*price(-168h)
        expected = 0.4 * history.iloc[-24] + 0.6 * history.iloc[-168]
        self.assertAlmostEqual(fc[0], expected)


class TestBacktest(unittest.TestCase):
    def test_perfect_is_upper_bound(self):
        idx = pd.date_range("2025-01-01", periods=24 * 60, freq="1h",
                            tz="Europe/Berlin")
        rng = np.random.default_rng(11)
        daily_shape = 60 * np.sin((idx.hour - 6) / 24 * 2 * np.pi)
        prices = pd.Series(90 + daily_shape + rng.normal(0, 25, len(idx)),
                           index=idx)
        out = run_all(prices, BatteryConfig(), warmup_days=14)
        s = out["summary"]
        self.assertGreaterEqual(
            s.loc["perfect_foresight", "net_margin_eur"] + 1.0,
            s.loc["rolling_forecast", "net_margin_eur"],
        )
        self.assertEqual(len(out["dispatch"]["rolling_forecast"]), 24 * 46)


if __name__ == "__main__":
    unittest.main()
