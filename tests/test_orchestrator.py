"""Smoke tests for the rule-based orchestrator."""
from chargemind.agents.llm_orchestrator import (
    DEFAULT_CONSTITUTION,
    RuleBasedOrchestrator,
    TariffDecision,
)


def _decision(price: float = 0.30, base: float = 0.30,
              ratio: float = 0.5, renew: float = 0.3):
    return TariffDecision(
        timestamp="2026-05-01T18:00:00Z",
        station_id=0,
        proposed_price=price,
        projected_price=price,
        base_price=base,
        forecast_demand=20.0,
        renewable_share=renew,
        transformer_load_ratio=ratio,
    )


def test_passes_with_normal_decision():
    orch = RuleBasedOrchestrator()
    report = orch.audit(_decision())
    assert report.passed
    assert "satisfied" in report.explanation.lower()


def test_violates_price_cap():
    orch = RuleBasedOrchestrator()
    report = orch.audit(_decision(price=1.5, base=0.30))
    assert not report.passed
    names = {v.name for v in report.violations}
    assert "regulatory_price_cap" in names


def test_translate_simple_rule():
    orch = RuleBasedOrchestrator()
    rule = orch.translate_rule("Maximum price <= 0.6 dollars per kwh")
    assert rule.expr == "projected_price <= 0.6"
    assert rule.severity == "critical"


def test_default_constitution_has_expected_rules():
    names = {r.name for r in DEFAULT_CONSTITUTION}
    assert {"regulatory_price_cap", "anti_gouging",
            "grid_load_warning", "green_window_discount",
            "fairness_disparity"}.issubset(names)
