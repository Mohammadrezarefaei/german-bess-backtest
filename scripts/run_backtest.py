"""Run the backtest, write results, figures and the one-page PDF."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bess_backtest.backtest import run_all
from bess_backtest.config import BatteryConfig
from bess_backtest.data import load_csv
from bess_backtest.plots import make_figures
from bess_backtest.report import make_one_page_pdf

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    prices = load_csv(ROOT / "data" / "prices_de_lu_hourly.csv")
    cfg = BatteryConfig()
    out = run_all(prices, cfg, warmup_days=14)

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    out["summary"].round(2).to_csv(results / "summary.csv")
    for name, dispatch in out["dispatch"].items():
        dispatch.round(4).to_csv(results / f"dispatch_{name}.csv.gz",
                                 compression="gzip")
    meta = {
        "config": asdict(cfg),
        "forecast_metrics": out["forecast_metrics"],
        "eval_start": str(out["eval_prices"].index.min()),
        "eval_end": str(out["eval_prices"].index.max()),
        "price_mean_eur_mwh": float(out["eval_prices"].mean()),
        "price_min_eur_mwh": float(out["eval_prices"].min()),
        "price_max_eur_mwh": float(out["eval_prices"].max()),
        "negative_price_hours": int((out["eval_prices"] < 0).sum()),
    }
    (results / "meta.json").write_text(json.dumps(meta, indent=2))

    # Degradation-cost sensitivity for the tradable strategy.
    rows = []
    for cost in (0.0, 10.0, 20.0, 30.0, 40.0):
        sens_cfg = BatteryConfig(degradation_eur_per_mwh_discharge=cost)
        sens = run_all(prices, sens_cfg, warmup_days=14)
        rows.append(
            {
                "degradation_eur_per_mwh": cost,
                "rolling_net_eur": sens["summary"].loc["rolling_forecast", "net_margin_eur"],
                "rolling_efc": sens["summary"].loc["rolling_forecast", "equivalent_full_cycles"],
                "perfect_net_eur": sens["summary"].loc["perfect_foresight", "net_margin_eur"],
            }
        )
    import pandas as pd

    pd.DataFrame(rows).round(2).to_csv(results / "sensitivity_degradation.csv",
                                       index=False)

    make_figures(out, ROOT / "figures")
    make_one_page_pdf(out, cfg, meta, ROOT / "german-bess-backtest-one-pager.pdf")
    print(out["summary"].round(1).to_string())
    print(out["forecast_metrics"])


if __name__ == "__main__":
    main()
