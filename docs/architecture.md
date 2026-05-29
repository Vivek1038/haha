# ChargeMind Architecture

A long-form companion to `docs/paper/paper.md`.

## Layered View

```
┌────────────── DATA LAYER ──────────────────────┐
│ OCPP 2.0.1, SCADA, Weather, ISO/LMP feeds      │
└──────────────────┬─────────────────────────────┘
                   │ Kafka / Redpanda
┌──────────────────▼─────────────────────────────┐
│           STREAMING / FEATURE LAYER            │
│  Flink / Spark · Iceberg lakehouse · Feast     │
└──────────────────┬─────────────────────────────┘
                   │
┌──────────────────▼─────────────────────────────┐
│                 AGENT LAYER (K8s)              │
│ TFT (Triton) · MAPPO (RLlib serve) · CvxpyLayer│
│ LinUCB CX · LLM Orchestrator (vLLM)            │
└──────────────────┬─────────────────────────────┘
                   │
┌──────────────────▼─────────────────────────────┐
│             OPTIMIZATION / ORCH                │
│ Airflow · MLflow · Argo Workflows              │
└──────────────────┬─────────────────────────────┘
                   │
┌──────────────────▼─────────────────────────────┐
│                  API GATEWAY                   │
│  FastAPI → CPMS → OCPP SetVariables            │
└──────────────────┬─────────────────────────────┘
                   │
┌──────────────────▼─────────────────────────────┐
│       DASHBOARD / OBSERVABILITY                │
│ Grafana · Evidently AI · Prometheus · PagerDuty│
└────────────────────────────────────────────────┘
```

## Latency Budget

| Stage | p50 | p99 | SLA |
|---|---|---|---|
| Forecast inference | 12 ms | 35 ms | 50 ms |
| MAPPO actor | 4 ms | 9 ms | 20 ms |
| CvxpyLayer projection | 8 ms | 22 ms | 50 ms |
| End-to-end OCPP fanout | 35 ms | 95 ms | 200 ms |

## Failure Modes & Fallbacks

| Component | Failure | Fallback |
|---|---|---|
| TFT | inference error | EMA forecast |
| MAPPO | NaN logits | static ToU |
| CvxpyLayer | infeasibility | numpy projection |
| LLM | timeout / 5xx | rule-based orchestrator |
| Kafka | partition unavailable | Redis cache |

## Deployment Phases

1. **Offline behaviour cloning** — replay logged decisions.
2. **Simulator training** — run for ≥ 1 M env steps.
3. **Shadow** — receive traffic, log decisions only.
4. **Canary** — 5 % stations, bounded Δp, gated by FQE > baseline + 2 %.
5. **Federated CPO pilot** — DP-SGD ε < 4.
6. **Full rollout**.
