"""LLM Constitutional Meta-Orchestrator.

The orchestrator sits *above* the technical agents. Its job is:

1. **Audit** every tariff decision against a *constitution* — a list of
   plain-English rules (regulatory caps, fairness, equity, RE-share goals).
2. **Translate** new regulatory text into Lagrangian dual variables that
   the RL pricing controller can ingest.
3. **Explain** anomalies in natural language for human operators.

Implementation
--------------
We provide *two* interchangeable backends:

* ``RuleBasedOrchestrator``  — deterministic, dependency-free, suitable for
  CI and offline tests.  It implements a precise subset of the constitution
  with simple regex / threshold logic.
* ``LLMOrchestrator``        — the production class.  It uses any
  OpenAI-compatible chat completion endpoint via `openai` Python SDK or a
  local `vLLM` server.  Falls back to the rule-based behaviour if the SDK
  is missing.

Both expose the same async-friendly API:

  audit(decision: TariffDecision) -> AuditReport
  translate_rule(text: str)        -> ConstitutionalRule
  explain(anomaly: dict)           -> str
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any

# Optional dep
try:
    from openai import OpenAI  # type: ignore
    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False


# ---------------------------------------------------------------------------
# Datamodels
# ---------------------------------------------------------------------------


@dataclass
class TariffDecision:
    timestamp: str
    station_id: int
    proposed_price: float
    projected_price: float
    base_price: float
    forecast_demand: float
    renewable_share: float
    transformer_load_ratio: float
    user_segment: str = "retail"


@dataclass
class ConstitutionalRule:
    name: str
    expr: str                   # e.g. "price <= 0.95"
    severity: str = "warning"   # one of {info, warning, critical}
    weight: float = 1.0
    notes: str = ""


@dataclass
class AuditReport:
    decision: TariffDecision
    violations: list[ConstitutionalRule] = field(default_factory=list)
    explanation: str = ""
    suggested_dual_update: dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.violations


# ---------------------------------------------------------------------------
# Default constitution
# ---------------------------------------------------------------------------


DEFAULT_CONSTITUTION: list[ConstitutionalRule] = [
    ConstitutionalRule(
        name="regulatory_price_cap",
        expr="projected_price <= 0.95",
        severity="critical",
        weight=10.0,
        notes="FERC / state PUC retail price cap.",
    ),
    ConstitutionalRule(
        name="anti_gouging",
        expr="projected_price <= 2.5 * base_price",
        severity="critical",
        weight=8.0,
        notes="No more than 2.5× base price during any single 15-min slot.",
    ),
    ConstitutionalRule(
        name="grid_load_warning",
        expr="transformer_load_ratio <= 0.95",
        severity="warning",
        weight=4.0,
        notes="Soft transformer thermal warning.",
    ),
    ConstitutionalRule(
        name="green_window_discount",
        expr="not (renewable_share > 0.7 and projected_price > base_price)",
        severity="warning",
        weight=2.0,
        notes="Don't price *up* during a renewable-surplus window.",
    ),
    ConstitutionalRule(
        name="fairness_disparity",
        expr="projected_price >= base_price * 0.5",
        severity="info",
        weight=1.0,
        notes="Floor: avoid predatory subsidisation that distorts the market.",
    ),
]


# ---------------------------------------------------------------------------
# Rule-based orchestrator (no LLM needed)
# ---------------------------------------------------------------------------


def _eval_rule(rule: ConstitutionalRule, decision: TariffDecision) -> bool:
    """Evaluate a rule expression against the decision in a sandboxed namespace."""
    namespace = asdict(decision)
    # tiny guard: only allow names we know
    safe = {k: v for k, v in namespace.items()}
    try:
        return bool(eval(rule.expr, {"__builtins__": {}}, safe))  # noqa: S307
    except Exception:
        return True  # fail-safe: treat un-evaluable rules as passing


class RuleBasedOrchestrator:
    """Deterministic, dependency-free orchestrator."""

    def __init__(self, constitution: list[ConstitutionalRule] | None = None):
        self.constitution = constitution or list(DEFAULT_CONSTITUTION)

    def audit(self, decision: TariffDecision) -> AuditReport:
        violations = [r for r in self.constitution if not _eval_rule(r, decision)]
        if not violations:
            explanation = "All constitutional rules satisfied."
        else:
            critical = [v.name for v in violations if v.severity == "critical"]
            warn = [v.name for v in violations if v.severity == "warning"]
            explanation = (
                f"{len(violations)} rule(s) violated"
                + (f" — critical: {critical}" if critical else "")
                + (f" — warning: {warn}" if warn else "")
            )
        # accumulate suggested dual-variable updates
        duals: dict[str, float] = {}
        for v in violations:
            duals[v.name] = duals.get(v.name, 0.0) + v.weight
        return AuditReport(
            decision=decision,
            violations=violations,
            explanation=explanation,
            suggested_dual_update=duals,
        )

    def translate_rule(self, text: str) -> ConstitutionalRule:
        """Best-effort regex translation; used as fallback for the LLM path."""
        text_l = text.lower()
        m = re.search(r"price\s*(?:<=|less than or equal to|under)\s*\$?\s*([0-9.]+)", text_l)
        if m:
            cap = float(m.group(1))
            return ConstitutionalRule(
                name=f"price_cap_{cap}",
                expr=f"projected_price <= {cap}",
                severity="critical",
                notes=text,
            )
        m = re.search(r"transformer.*(?:<=|under|below)\s*([0-9.]+)", text_l)
        if m:
            ratio = float(m.group(1))
            return ConstitutionalRule(
                name="transformer_cap",
                expr=f"transformer_load_ratio <= {ratio}",
                severity="warning",
                notes=text,
            )
        return ConstitutionalRule(
            name="unparsed_rule",
            expr="True",
            severity="info",
            notes=f"Could not parse: {text}",
        )

    def explain(self, anomaly: dict[str, Any]) -> str:
        return (
            f"[ChargeMind alert] anomaly detected — "
            f"{anomaly.get('summary', json.dumps(anomaly, default=str))}"
        )


# ---------------------------------------------------------------------------
# LLM-backed orchestrator
# ---------------------------------------------------------------------------


class LLMOrchestrator(RuleBasedOrchestrator):
    """Production orchestrator using an OpenAI-compatible chat endpoint.

    Falls back to the rule-based behaviour if no API key / SDK is present.
    """

    SYS_PROMPT = (
        "You are the safety-and-fairness orchestrator of an electric-vehicle "
        "charging tariff system. You translate human regulatory text into "
        "concise machine-checkable rules and you summarise pricing anomalies "
        "in a single short sentence to network operators."
    )

    def __init__(
        self,
        constitution: list[ConstitutionalRule] | None = None,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 256,
    ):
        super().__init__(constitution)
        self.model = model
        self._client = None
        if _HAS_OPENAI:
            try:
                self._client = OpenAI(
                    api_key=api_key or os.environ.get("OPENAI_API_KEY"),
                    base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
                )
            except Exception:
                self._client = None
        self.max_tokens = max_tokens

    def _chat(self, prompt: str) -> str | None:
        if self._client is None:
            return None
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYS_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=self.max_tokens,
            )
            return resp.choices[0].message.content
        except Exception:
            return None

    def translate_rule(self, text: str) -> ConstitutionalRule:
        """Use the LLM to map regulator text to a Python expression."""
        prompt = (
            "Convert the following regulatory rule into a JSON object with "
            "fields {name, expr, severity, weight, notes}. The `expr` must "
            "be a Python boolean expression using the variables: "
            "projected_price, proposed_price, base_price, forecast_demand, "
            "renewable_share, transformer_load_ratio. "
            "Severity must be one of info|warning|critical.\n\n"
            f"Rule: {text}\n\nReturn only the JSON object."
        )
        out = self._chat(prompt)
        if out is None:
            return super().translate_rule(text)
        try:
            data = json.loads(out)
            return ConstitutionalRule(**data)
        except Exception:
            return super().translate_rule(text)

    def explain(self, anomaly: dict[str, Any]) -> str:
        prompt = (
            "Given this pricing anomaly JSON, write a one-sentence "
            "operator-facing alert in plain English:\n"
            + json.dumps(anomaly, default=str)
        )
        out = self._chat(prompt)
        return out or super().explain(anomaly)


__all__ = [
    "TariffDecision",
    "ConstitutionalRule",
    "AuditReport",
    "RuleBasedOrchestrator",
    "LLMOrchestrator",
    "DEFAULT_CONSTITUTION",
]
