from dataclasses import dataclass


@dataclass(frozen=True)
class BatteryConfig:
    """Physical and economic assumptions for the backtest asset.

    Defaults: 10 MW / 20 MWh LFP system, 10-90% usable SoC window,
    93% one-way efficiency (86.5% round trip), degradation valued at
    EUR 20 per MWh discharged. All values are explicit assumptions,
    not vendor guarantees.
    """

    power_mw: float = 10.0
    capacity_mwh: float = 20.0
    soc_min_frac: float = 0.10
    soc_max_frac: float = 0.90
    eta_charge: float = 0.93
    eta_discharge: float = 0.93
    degradation_eur_per_mwh_discharge: float = 20.0
    initial_soc_frac: float = 0.50

    @property
    def soc_min_mwh(self) -> float:
        return self.soc_min_frac * self.capacity_mwh

    @property
    def soc_max_mwh(self) -> float:
        return self.soc_max_frac * self.capacity_mwh

    @property
    def initial_soc_mwh(self) -> float:
        return self.initial_soc_frac * self.capacity_mwh

    def validate(self) -> None:
        if self.power_mw <= 0 or self.capacity_mwh <= 0:
            raise ValueError("power and capacity must be positive")
        if not 0 <= self.soc_min_frac < self.soc_max_frac <= 1:
            raise ValueError("require 0 <= soc_min < soc_max <= 1")
        if not (0 < self.eta_charge <= 1 and 0 < self.eta_discharge <= 1):
            raise ValueError("efficiencies must be in (0, 1]")
        if self.degradation_eur_per_mwh_discharge < 0:
            raise ValueError("degradation cost cannot be negative")
        if not self.soc_min_frac <= self.initial_soc_frac <= self.soc_max_frac:
            raise ValueError("initial SoC outside usable window")
