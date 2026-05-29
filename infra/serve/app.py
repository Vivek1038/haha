"""FastAPI gateway exposing the ChargeMind decision pipeline.

Endpoints
---------
GET  /healthz                            liveness
POST /v1/price/propose                   MAPPO price proposal + safety projection
POST /v1/cx/recommend                    CX bandit recommendation
POST /v1/orchestrator/audit              constitutional audit
GET  /v1/forecast/demand?station_id=…    last-cached quantile demand forecast
"""
from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chargemind.agents.cx_bandit import CustomerExperienceAgent, CXReward
from chargemind.agents.llm_orchestrator import (
    LLMOrchestrator,
    TariffDecision,
)
from chargemind.envs.chargemind_sim import ChargeMindEnv, EnvConfig
from chargemind.envs.distflow import make_synthetic_radial
from chargemind.agents.grid_safety_projector import GridSafetyProjector

app = FastAPI(title="ChargeMind", version="0.1.0")

# ---- in-memory state (production: Redis / Feast) ----
_env = ChargeMindEnv(EnvConfig())
_topology = _env.topology
_safety = GridSafetyProjector(_topology)
_cx = CustomerExperienceAgent(context_dim=12)
_orchestrator = LLMOrchestrator()


# ---------------------------- schemas -----------------------------


class PriceProposal(BaseModel):
    proposed_prices: list[float] = Field(..., description="Per-station tariff USD/kWh")
    previous_prices: list[float]
    nominal_load_kw: list[float]


class PriceResponse(BaseModel):
    projected_prices: list[float]
    safety_active: bool


class CXContext(BaseModel):
    context: list[float] = Field(..., min_length=1, max_length=64)


class CXResponse(BaseModel):
    action: str
    arm: int
    scores: list[float]


class CXFeedback(BaseModel):
    arm: int
    context: list[float]
    booked: bool
    margin_usd: float
    wait_minutes: float


class AuditRequest(BaseModel):
    decision: dict[str, Any]


# ---------------------------- routes ------------------------------


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "version": app.version}


@app.post("/v1/price/propose", response_model=PriceResponse)
def propose(req: PriceProposal) -> PriceResponse:
    p_tilde = np.asarray(req.proposed_prices, dtype=np.float32)
    p_prev = np.asarray(req.previous_prices, dtype=np.float32)
    nominal = np.asarray(req.nominal_load_kw, dtype=np.float32)
    if not (len(p_tilde) == len(p_prev) == len(nominal) == _env.n_agents):
        raise HTTPException(400, f"vector length must equal {_env.n_agents}")
    projected = _safety.project(p_tilde, p_prev, nominal)
    return PriceResponse(projected_prices=projected.tolist(), safety_active=True)


@app.post("/v1/cx/recommend", response_model=CXResponse)
def cx_recommend(req: CXContext) -> CXResponse:
    rec = _cx.recommend(np.asarray(req.context, dtype=np.float32))
    return CXResponse(action=rec["action"], arm=rec["arm"],
                      scores=rec["scores"].tolist())


@app.post("/v1/cx/feedback")
def cx_feedback(fb: CXFeedback) -> dict[str, str]:
    _cx.feedback(fb.arm, np.asarray(fb.context, dtype=np.float32),
                 CXReward(fb.booked, fb.margin_usd, fb.wait_minutes))
    return {"status": "ok"}


@app.post("/v1/orchestrator/audit")
def audit(req: AuditRequest) -> dict[str, Any]:
    decision = TariffDecision(**req.decision)
    report = _orchestrator.audit(decision)
    return {
        "passed": report.passed,
        "explanation": report.explanation,
        "violations": [v.name for v in report.violations],
        "duals": report.suggested_dual_update,
    }


@app.get("/v1/forecast/demand")
def forecast(station_id: int) -> dict[str, Any]:
    if station_id < 0 or station_id >= _env.n_agents:
        raise HTTPException(404, "unknown station")
    # placeholder synthetic forecast for the gateway demo
    horizon = 96
    rng = np.random.default_rng(station_id)
    base = 30.0 + 10.0 * np.sin(np.linspace(0, 4 * np.pi, horizon))
    return {
        "station_id": station_id,
        "horizon_steps": horizon,
        "q10": (base * 0.7 + rng.normal(0, 1, horizon)).tolist(),
        "q50": (base + rng.normal(0, 1, horizon)).tolist(),
        "q90": (base * 1.3 + rng.normal(0, 1, horizon)).tolist(),
    }
