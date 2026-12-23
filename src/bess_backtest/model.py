"""LP dispatch model solved with HiGHS via scipy.optimize.linprog.

Variables per interval t: charge MW, discharge MW, stored energy MWh.
Objective (maximise): sum_t price_t * (discharge_t - charge_t) * dt
                      - degradation_cost * discharge_t * dt
                      + salvage_value * soc_T

No binary charge/discharge indicator is used: with efficiency losses
and a positive degradation cost, simultaneous charge and discharge is
never profitable at a single price, so the LP relaxation is exact for
this single-market problem. A binary would be needed once reserve
products or must-run constraints enter the model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy import sparse

from .config import BatteryConfig


def optimise_dispatch(
    prices_eur_mwh: np.ndarray,
    cfg: BatteryConfig,
    dt_hours: float = 1.0,
    initial_soc_mwh: float | None = None,
    salvage_eur_per_mwh_stored: float = 0.0,
    terminal_soc_min_mwh: float | None = None,
) -> pd.DataFrame:
    cfg.validate()
    prices = np.asarray(prices_eur_mwh, dtype=float)
    if prices.ndim != 1 or len(prices) == 0:
        raise ValueError("prices must be a non-empty 1-D array")
    if np.isnan(prices).any():
        raise ValueError("prices contain NaN")
    n = len(prices)
    soc0 = cfg.initial_soc_mwh if initial_soc_mwh is None else initial_soc_mwh
    if not cfg.soc_min_mwh - 1e-9 <= soc0 <= cfg.soc_max_mwh + 1e-9:
        raise ValueError("initial SoC outside usable window")

    # Variable order: [charge(n), discharge(n), soc(n)] ; soc[t] = end of t
    c = np.zeros(3 * n)  # linprog minimises
    c[0:n] = prices * dt_hours
    c[n : 2 * n] = -(prices - cfg.degradation_eur_per_mwh_discharge) * dt_hours
    c[3 * n - 1] = -salvage_eur_per_mwh_stored

    # Energy balance: soc[t] - soc[t-1] - eta_c*dt*charge[t]
    #                 + dt/eta_d*discharge[t] = 0  (soc[-1] := soc0)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n)
    for t in range(n):
        rows += [t, t, t]
        cols += [2 * n + t, t, n + t]
        vals += [1.0, -cfg.eta_charge * dt_hours, dt_hours / cfg.eta_discharge]
        if t == 0:
            rhs[t] = soc0
        else:
            rows.append(t)
            cols.append(2 * n + t - 1)
            vals.append(-1.0)
    a_eq = sparse.csr_matrix((vals, (rows, cols)), shape=(n, 3 * n))

    bounds = (
        [(0, cfg.power_mw)] * n
        + [(0, cfg.power_mw)] * n
        + [(cfg.soc_min_mwh, cfg.soc_max_mwh)] * n
    )
    if terminal_soc_min_mwh is not None:
        lo, hi = bounds[3 * n - 1]
        bounds[3 * n - 1] = (max(lo, terminal_soc_min_mwh), hi)

    res = linprog(c, A_eq=a_eq, b_eq=rhs, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")

    charge = np.clip(res.x[0:n], 0, None)
    discharge = np.clip(res.x[n : 2 * n], 0, None)
    soc = res.x[2 * n : 3 * n]
    return pd.DataFrame(
        {
            "price_eur_mwh": prices,
            "charge_mw": charge,
            "discharge_mw": discharge,
            "soc_mwh": soc,
        }
    )


def settle(dispatch: pd.DataFrame, actual_prices: np.ndarray, cfg: BatteryConfig,
           dt_hours: float = 1.0) -> dict:
    """Value an implemented dispatch at realised prices."""
    p = np.asarray(actual_prices, dtype=float)
    charge_mwh = dispatch["charge_mw"].to_numpy() * dt_hours
    discharge_mwh = dispatch["discharge_mw"].to_numpy() * dt_hours
    gross = float(np.sum(p * (discharge_mwh - charge_mwh)))
    degradation = float(cfg.degradation_eur_per_mwh_discharge * discharge_mwh.sum())
    return {
        "gross_margin_eur": gross,
        "degradation_cost_eur": degradation,
        "net_margin_eur": gross - degradation,
        "charged_mwh": float(charge_mwh.sum()),
        "discharged_mwh": float(discharge_mwh.sum()),
        "equivalent_full_cycles": float(
            discharge_mwh.sum() / (cfg.soc_max_mwh - cfg.soc_min_mwh)
        ),
    }
