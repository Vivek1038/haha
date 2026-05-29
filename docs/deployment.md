# ChargeMind Deployment Plan

| Month | Milestone | Owner | Risk |
|-------|-----------|-------|------|
| 1     | Data ingestion (OCPP, LMP, weather) and feature store | Data Eng | Low |
| 2     | TFT forecaster v1; baseline ToU benchmark             | ML Eng | Low |
| 3     | DistFlow simulator; safety projector                   | ML Eng + Grid Eng | Medium |
| 4     | MAPPO offline training (BC + sim)                      | ML Eng | Medium |
| 5     | Shadow deployment, OPE harness                         | ML + SRE | Low |
| 6     | Canary 5% stations, A/B vs ToU                         | Product + SRE | Medium |
| 7     | LLM orchestrator integration, full observability       | ML Eng | Medium |
| 8     | Federated CPO pilot                                    | Product + Legal | High |
| 9     | Full rollout, paper submission, patent filings         | Leadership | Low |

## Promotion gates

A model can be promoted from **Shadow → Canary** only when:

- Off-policy estimated value beats the production policy by ≥ 2 % with
  bootstrap CI excluding zero;
- Counterfactual hard-violation rate is ≤ 0.1 %;
- Theil price-disparity index across user clusters is ≤ 0.05;
- LLM orchestrator audit pass-rate ≥ 99 %.

## Kill switches

* `kubectl set env deploy/chargemind-prod CHARGEMIND_MODE=safe` — locks
  every station to its previous price for 24 h.
* `kubectl scale deploy/chargemind-prod --replicas=0` — disables the
  pricing service and falls back to the CPMS's ToU schedule.
