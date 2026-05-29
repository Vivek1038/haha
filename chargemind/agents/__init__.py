"""ChargeMind agents (lazy imports — heavy deps loaded on demand)."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chargemind.agents.demand_forecaster_tft import DemandForecaster
    from chargemind.agents.renewable_forecaster import RenewableForecaster
    from chargemind.agents.price_optimizer_mappo import PriceOptimizer
    from chargemind.agents.grid_safety_projector import GridSafetyProjector
    from chargemind.agents.cx_bandit import CustomerExperienceAgent
    from chargemind.agents.llm_orchestrator import (
        LLMOrchestrator, RuleBasedOrchestrator, TariffDecision,
    )

_LAZY = {
    "DemandForecaster":         "chargemind.agents.demand_forecaster_tft",
    "RenewableForecaster":      "chargemind.agents.renewable_forecaster",
    "PriceOptimizer":           "chargemind.agents.price_optimizer_mappo",
    "GridSafetyProjector":      "chargemind.agents.grid_safety_projector",
    "CustomerExperienceAgent":  "chargemind.agents.cx_bandit",
    "LLMOrchestrator":          "chargemind.agents.llm_orchestrator",
    "RuleBasedOrchestrator":    "chargemind.agents.llm_orchestrator",
    "TariffDecision":           "chargemind.agents.llm_orchestrator",
}


def __getattr__(name: str):
    if name in _LAZY:
        mod = importlib.import_module(_LAZY[name])
        attr = getattr(mod, name)
        globals()[name] = attr
        return attr
    raise AttributeError(f"module 'chargemind.agents' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY.keys()))


__all__ = list(_LAZY.keys())
